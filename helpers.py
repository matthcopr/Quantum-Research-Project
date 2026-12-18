import time
from itertools import product

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import hellinger_fidelity
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2 as Sampler
from scipy.optimize import minimize

MODES = ('hot', 'cold', 'active_min', 'active_max')



def get_f(h, J, x):
    f = 0.0

    for i in h.keys():
        f += h[i] if x[i] == '1' else -h[i] # add weight if spin is posi
    for i, j in J.keys():
        f += J[i, j] if x[i] == x[j] else -J[i, j] # add weight if 2 connected nodes are same spin

    return f # return value of ising energy


def build_qaoa(G, h, J, p):
    n = G.number_of_nodes() # one qubit per graph node
    pqc = QuantumCircuit(n)
    pqc.h(range(n)) # appy Hadamard to all qubits to apply superposition
    params = {}

    for l in range(p): # build p layers
        params[f'g_{l}'] = Parameter(f'g_{l}')
        params[f'b_{l}'] = Parameter(f'b_{l}')
        pqc.barrier()

        # cost layer
        for i in h.keys():
            pqc.rz(h[i] * params[f'g_{l}'], i)

        for i, j in J.keys():
            pqc.cx(i, j)
            pqc.rz(J[i, j] * params[f'g_{l}'], j)
            pqc.cx(i, j)

        pqc.barrier()

        # mixer layer
        for i in range(n):
            pqc.rx(params[f'b_{l}'], i)

        pqc.barrier()

    pqc.measure_all()

    return pqc, params


def train(circ, params, inst, sampler, x0, shots, maxiter):
    cost = inst['cost'] # get problem instance cost

    def objective(theta): # value to minimize
        c = circ.assign_parameters(dict(zip(params.keys(), theta)))
        counts = sampler.run([c], shots=shots).result()[0].data.meas.get_counts()

        return sum(freq * cost[x[::-1]] for x, freq in counts.items()) / sum(counts.values()) # average cost over samples
    
    return minimize(objective, x0, method='COBYLA', options={'maxiter': maxiter}) # optimize for lowest average cost found




_PM_CACHE = {}


def get_pm(backend, k): #if not exist create pass manager to rewrite the circuit into something the chip can run
    subset=tuple(range(14))
    key = (backend.name, k, tuple(subset))

    if key not in _PM_CACHE:
        _PM_CACHE[key] = generate_preset_pass_manager(backend=backend, optimization_level=1, seed_transpiler=42, initial_layout=list(subset[:k]))

    return _PM_CACHE[key]


def compile_stats(pqc, backend): # returns the new circuit after being run through the pm along with stats
    isa = get_pm(backend, pqc.num_qubits).run(pqc)
    cx_before = pqc.num_nonlocal_gates()
    cx_after = isa.num_nonlocal_gates()
    swaps = max(0, round((cx_after - cx_before) / 3)) # estimated amount of swaps

    return isa, isa.depth(), cx_after, swaps





def freeze(G, h, J, nodes, spins):
    s = dict(zip(nodes, spins)) # pair each frozen qubit with its spin
    mapping = [v for v in sorted(G.nodes) if v not in s] # make list of non frozen qubits with respect to old positions
    new = {old: i for i, old in enumerate(mapping)} # make list of non forzen qubits with respect to new positions

    h2 = {new[v]: float(h[v]) for v in mapping} # map qubit to weight
    offset = sum(h[k] * s[k] for k in s) # value of frozen qubit weights
    J2 = {}

    for (i, j), w in J.items():
        if i in s and j in s: # both qubits are frozen so add to offset
            offset += w * s[i] * s[j]
        elif i in s: # first is frozen, change weight of second to match weight of first if weight on edge is positive else change to not match
            h2[new[j]] += w * s[i]
        elif j in s: # second is frozen
            h2[new[i]] += w * s[j]
        else: # neither is frozen add to seperate list of edges with weight copied over
            a, b = sorted((new[i], new[j]))
            J2[a, b] = w

    G2 = nx.Graph()
    G2.add_nodes_from(range(len(mapping)))
    G2.add_edges_from(J2.keys()) # create smaller graph of qubits and edges not involved with frozen qubits

    return G2, h2, J2, offset, mapping


def expand_bits(y, nodes, spins, mapping, n): # rebuilds full graph, puts each qubit back to its original spot
    out = ['0'] * n

    for i, b in enumerate(y):
        out[mapping[i]] = b

    for k, sk in zip(nodes, spins):
        out[k] = '1' if sk == 1 else '0'

    return ''.join(out) # output as string


def expand_counts(counts, nodes, spins, mapping, n): # expand to full, map full version to count
    full = {}

    for x, c in counts.items():
        key = expand_bits(x[::-1], nodes, spins, mapping, n)
        full[key] = full.get(key, 0) + c #

    return full


def sub_cost(inst, nodes, spins, mapping): # map cost to each sub problem made
    n = inst['G'].number_of_nodes()
    k = len(mapping)

    return {''.join(y): inst['cost'][expand_bits(''.join(y), nodes, spins, mapping, n)] for y in product('01', repeat=k)}


def subproblems(inst, nodes):
    out = []

    for spins in product([-1, 1], repeat=len(nodes)): # all different spin position combinations the qubits can be frozen to
        G2, h2, J2, offset, mapping = freeze(inst['G'], inst['h'], inst['J'], nodes, spins) # make every sub problem
        out.append(dict(spins=spins, G=G2, h=h2, J=J2, offset=offset, mapping=mapping, cost=sub_cost(inst, nodes, spins, mapping))) # pack everything about each sub problem into out

    return out


def check_freeze(inst, nodes): # go through every subproblem and check if it has the same results as the full problem
    for sp in subproblems(inst, nodes):
        for y, full_cost in sp['cost'].items():
            assert abs(get_f(sp['h'], sp['J'], y) + sp['offset'] - full_cost) < 1e-9

    return True





def select_nodes(inst, m, mode, backend=None, p_select=1): # pick qubits to freeze in all four different ways
    G = inst['G']
    chosen, n_tr, tr_list, sec_list, t0 = [], 0, [], [], time.time()

    for _ in range(m): #freeze m qubits
        rest = G.subgraph([v for v in G.nodes if v not in chosen])
        cands = sorted(rest.nodes)

        if mode == 'hot': # pick with most connections
            pick = max(cands, key=lambda v: (rest.degree(v), v))
        elif mode == 'cold': # pick with least connections
            pick = min(cands, key=lambda v: (rest.degree(v), v))
        elif mode in ('active_min', 'active_max'):
            scores = {}

            for v in cands: # try all qubits
                trial = chosen + [v]
                G2, h2, J2, _, _ = freeze(G, inst['h'], inst['J'], trial, [1] * len(trial)) # compile for the real machines
                pqc, _ = build_qaoa(G2, h2, J2, p_select)
                scores[v] = compile_stats(pqc, backend)[2]
                n_tr += 1

            sign = 1 if mode == 'active_min' else -1
            pick = min(cands, key=lambda v: (sign * scores[v], v)) # return the one with the least / most cx gates
        else:
            raise ValueError(mode)
        
        chosen.append(pick)
        tr_list.append(n_tr)
        sec_list.append(time.time() - t0)

    return chosen, tr_list, sec_list


def jaccard(a, b): # how similar 2 lists are the same
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0





def make_sampler(sim, noise_model=None): # read the name
    if sim == 'ideal':
        return Sampler(mode=AerSimulator(max_parallel_threads=1))
    
    return Sampler(mode=AerSimulator(noise_model=noise_model, method='density_matrix', max_parallel_threads=1))


def mode_condition(mode, m): # read the name
    if m == 0:
        return 'baseline'
    return 'anti' if mode in ('cold', 'active_max') else 'partial'

# runs one complete experiment
def run_condition(inst, labels, nodes, subs, compiled, p, run, noise_model, train_sim='ideal', eval_sims=('ideal', 'noisy'), want=None, shots=1024, maxiter=200):
    t0 = time.time() # part 1: set up quantum computers
    m, n = len(nodes), inst['G'].number_of_nodes()
    samplers = {'ideal': make_sampler('ideal')}

    if 'noisy' in eval_sims or train_sim == 'noisy':
        samplers['noisy'] = make_sampler('noisy', noise_model)

    sub_ev = {s: [] for s in samplers}
    full = {s: {} for s in samplers}
    nfev = 0

    for idx, (sp, (pqc, params, isa, *_)) in enumerate(zip(subs, compiled)): # part 2: train and test each subproblem

        init_seed = inst['seed'] * 100000 + m * 10000 + idx * 100 + p * 10 + run
        x0 = np.random.default_rng(init_seed).uniform(-np.pi / 2, np.pi / 2, 2 * p)
        circ = isa if train_sim == 'noisy' else pqc # choose which circuit to work with
        res = train(circ, params, {'cost': sp['cost']}, samplers[train_sim], x0, shots, maxiter) # pick random starting position
        nfev += res.nfev

        bound = isa.assign_parameters(dict(zip(params.keys(), res.x))) # lock positions, finished ready to test circuit

        for s in set(eval_sims) | {'ideal'}: # test on each computer
            counts = samplers[s].run([bound], shots=shots).result()[0].data.meas.get_counts() 
            sub_ev[s].append(sum(c * sp['cost'][x[::-1]] for x, c in counts.items()) / shots) # average score for puzzle and add to list
            for k, c in expand_counts(counts, nodes, sp['spins'], sp['mapping'], n).items(): # rebuild subproblems
                full[s][k] = full[s].get(k, 0) + c

    # get ready to score
    f_min = inst['f_min'] # best possible score
    gs = {x for x, c in inst['cost'].items() if c == f_min} # find every answer that give the best score
    n_edges = inst['G'].number_of_edges()
    topo, strat = inst['name'].split('|')
    seconds = time.time() - t0
    rows = []

    # record everything
    for li, lab in enumerate(labels):
        for s in eval_sims:
            if want is not None and (lab['mode'], s) not in want:
                continue

            total = sum(full[s].values())
            rows.append(dict(
                instance=inst['name'], topo=topo, strat=strat, inst_seed=inst['seed'],
                condition=mode_condition(lab['mode'], m), mode=lab['mode'], m=m,
                frozen_nodes=lab['frozen_nodes'],
                edge_ratio=(len(subs[0]['J']) / n_edges) if n_edges else 1.0,
                p=p, sim=s, trained_on=train_sim, shot_mode='per_circuit', run=run,
                AR=min(sub_ev[s]) / f_min, 
                AR_weighted=float(np.mean(sub_ev[s])) / f_min,
                P_gs=sum(full[s].get(x, 0) for x in gs) / total,
                best_cost=min(inst['cost'][x] for x in full[s]),
                hellinger=hellinger_fidelity(full['ideal'], full[s]) if s == 'noisy' else np.nan,
                depth=sum(c[3] for c in compiled), depth_max=max(c[3] for c in compiled),
                cx=sum(c[4] for c in compiled), cx_per_sub=compiled[0][4],
                swaps=sum(c[5] for c in compiled), n_sub=2 ** m, shots_total=shots * 2 ** m,
                nfev=nfev, seconds=seconds,
                n_transpiles=lab['n_transpiles'], select_seconds=lab['select_seconds'],
                reused=li > 0, same_as=labels[0]['mode'],
                layout='default', backend='aer_noisy_fez' if s == 'noisy' else 'aer_ideal',
            ))

    return rows






def _key(r):
    return (r['instance'], r['mode'], int(r['m']), int(r['p']), r['sim'], int(r['run']), r['trained_on'])


def sweep(instances, backend, noise_model, modes=MODES, m_values=(0, 1, 2, 3), p_values=(1, 2, 3), sims=('ideal', 'noisy'), runs=3, train_on='ideal', csv='results_frozen.csv', n_jobs=4, maxiter=200, shots=1024, save_every=1):

    import os
    import pandas as pd
    from joblib import Parallel, delayed

    rows = pd.read_csv(csv).to_dict('records') if os.path.exists(csv) else [] # is there already results

    for r in rows: # pick up from where left off
        if not isinstance(r.get('trained_on'), str): 
            r['trained_on'] = r['sim']
            
    done = {_key(r) for r in rows}

    jobs = [('ideal', tuple(sims))] if train_on == 'ideal' else [(s, (s,)) for s in sims]

    m_max = max(m_values)
    selections = {(inst['name'], mode): select_nodes(inst, m_max, mode, backend) for inst in instances for mode in modes}

    for p in p_values: # picking the qubits to freeze
        tasks, n_reused = [], 0

        for inst in instances:
            for m in m_values:
                groups = {}

                for mode in (modes if m > 0 else ['none']):
                    if m == 0:
                        nodes, tr, sec = [], 0, 0.0
                    else:
                        all_nodes, trs, secs = selections[inst['name'], mode]
                        nodes, tr, sec = all_nodes[:m], trs[m - 1], secs[m - 1]
                    groups.setdefault(tuple(sorted(nodes)), []).append(dict(mode=mode, frozen_nodes=' '.join(map(str, nodes)), n_transpiles=tr, select_seconds=sec))

                for nodes, labels in groups.items():
                    compiled = subs = None

                    for r in range(runs):
                        for train_sim, eval_sims in jobs:
                            want = {(lab['mode'], s) for lab in labels for s in eval_sims if (inst['name'], lab['mode'], m, p, s, r, train_sim) not in done}

                            if not want:
                                continue
                            if compiled is None:
                                subs = subproblems(inst, list(nodes))
                                compiled = []
                                for sp in subs:
                                    pqc, params = build_qaoa(sp['G'], sp['h'], sp['J'], p)
                                    compiled.append((pqc, params, *compile_stats(pqc, backend)))

                            n_reused += len(labels) - 1
                            tasks.append((inst, labels, list(nodes), subs, compiled, p, r, noise_model, train_sim, eval_sims, want, shots, maxiter))

        print(f'p={p}: {len(tasks)} trainings to do ({n_reused} more reused from identical node sets)')

        results = Parallel(n_jobs=n_jobs, return_as='generator_unordered')(delayed(run_condition)(*t) for t in tasks) # hand out the work
        
        for i, new_rows in enumerate(results, 1):
            rows += new_rows

            if i % save_every == 0 or i == len(tasks):
                pd.DataFrame(rows).to_csv(csv + '.tmp', index=False)
                os.replace(csv + '.tmp', csv)
                print(f'p={p}: {i}/{len(tasks)} done, saved', flush=True)

        print(f'p={p}: finished, saved to {csv}')
        
    return pd.DataFrame(rows), selections
