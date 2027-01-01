#!/usr/bin/env python3
"""Paired-opening baseline tournament for fixed 8x8 anchors."""
from __future__ import annotations
import sys, time, random, math, json, argparse
from pathlib import Path
from multiprocessing import Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chess
from tinychess.chess8.agents import RandomAgent, GreedyAgent, MinimaxAgent
from tinychess.chess8.rules import terminal_for, WHITE, BLACK

from tinychess.chess8.evaluate import EVALUATION_OPENINGS


def opening_fens():
    return list(EVALUATION_OPENINGS)


def make_agent(name):
    if name=="random": return RandomAgent()
    if name=="greedy": return GreedyAgent()
    if name.startswith("minimax_d"): return MinimaxAgent(int(name.split("d")[1]))
    raise ValueError(name)

def play_one(args):
    a_name,b_name,fen,seed,a_white_policy,max_plies = args
    # a_white_policy: True means A has White, False means A has Black
    rng=random.Random(seed)
    board=chess.Board(fen)
    a=make_agent(a_name); b=make_agent(b_name)
    plies=0
    term=None
    while True:
        term=terminal_for(board, max_plies)
        if term is not None: break
        agent = a if ((board.turn==chess.WHITE)==a_white_policy) else b
        mv=agent.choose(board, rng)
        if mv not in board.legal_moves:
            raise RuntimeError(f"illegal move {mv} by {agent}")
        board.push(mv); plies+=1
        term=terminal_for(board, max_plies)
        if term is not None: break
    res=term.result
    if res=="1/2-1/2": score=0.5
    elif (res=="1-0")==a_white_policy: score=1.0
    else: score=0.0
    return {"a":a_name,"b":b_name,"fen":fen,"result":res,"termination":term.reason,"plies":plies,"score_a":score,"a_white":a_white_policy}

def matchup(a,b,games,seed,max_plies=200,workers=16,openings=None):
    fens=openings or opening_fens()
    tasks=[]
    for i in range(games):
        fen=fens[(i//2)%len(fens)]
        # pair index modulo 2 controls a's color -> pairs of same opening with color swap
        a_white = (i%2==0)
        tasks.append((a,b,fen,seed*1000003+i,a_white,max_plies))
    t=time.time()
    with Pool(workers) as pool:
        rows=pool.map(play_one, tasks, chunksize=max(1,len(tasks)//(workers*4) or 1))
    dt=time.time()-t
    n=len(rows); s=sum(r['score_a'] for r in rows)/n
    w=sum(r['score_a']==1 for r in rows); d=sum(r['score_a']==0.5 for r in rows); l=n-w-d
    # pair averages by (fen, pair_idx): use raw pair ids from order
    pairs={}
    for idx,r in enumerate(rows):
        key=idx//2
        pairs.setdefault(key,[]).append(r['score_a'])
    ps=[sum(v)/len(v) for v in pairs.values() if len(v)==2]
    mean=sum(ps)/len(ps); var=sum((x-mean)**2 for x in ps)/(len(ps)-1) if len(ps)>1 else 0
    se=(var/len(ps))**0.5 if ps else 0
    # Wilson on raw scores (treat as wins)
    p=s; z=1.96; den=1+z*z/n; cen=(p+z*z/(2*n))/den; half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    terms={}
    for r in rows: terms[r['termination']]=terms.get(r['termination'],0)+1
    return {"a":a,"b":b,"games":n,"wins":w,"draws":d,"losses":l,"score":s,"elo":-400*math.log10(1/min(max(s,0.5/n),1-0.5/n)-1),"wilson":[max(0,cen-half),min(1,cen+half)],"pair_n":len(ps),"pair_se":se,"avg_plies":sum(r['plies'] for r in rows)/n,"seconds":dt,"terms":terms,"by_color_a_white":sum(r['score_a'] for r in rows if r['a_white'])/max(1,sum(1 for r in rows if r['a_white']))}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--a",default="random"); ap.add_argument("--b",default="greedy")
    ap.add_argument("--games",type=int,default=384); ap.add_argument("--seed",type=int,default=20261231)
    ap.add_argument("--workers",type=int,default=16); ap.add_argument("--max-plies",type=int,default=200)
    args=ap.parse_args()
    fens=opening_fens()
    print(f"validated {len(fens)} opening FENs", file=sys.stderr)
    r=matchup(args.a,args.b,args.games,args.seed,args.max_plies,args.workers,fens)
    print(json.dumps(r,indent=2))
