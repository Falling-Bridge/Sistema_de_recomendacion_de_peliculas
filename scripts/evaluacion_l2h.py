"""Evaluación end-to-end de L2H vs baseline (métricas del paper + proyecto).

Métricas (paper Sec. 4.1): Recall@K, NDCG@K, HR@K. Además Precision@K,
diversidad intra-lista (Hamming), novedad y cobertura (proyecto).

Protocolo (igual a evaluacion_final.py): split temporal por usuario (80/20),
relevante si rating >= 4.0 en test, muestra determinista de usuarios.

Uso:
  python3 evaluacion_l2h.py --data ml-32m --out resultados_l2h
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse, json, os, struct, time, ctypes
import numpy as np
import pandas as pd

SEED = 42
N_USUARIOS = 500
FRACCION_TEST = 0.2
RELEVANCIA_MIN = 4.0
TEMPERATURE_BASE = 0.0005  # calibrada para d=65536
POPULARITY_WEIGHT = 0.02

# ---------- carga ----------
def load_metadata(path):
    with open(path, 'rb') as f: data = f.read()
    off=0
    def u64():
        nonlocal off; v=struct.unpack_from('<Q',data,off)[0]; off+=8; return v
    def u32():
        nonlocal off; v=struct.unpack_from('<I',data,off)[0]; off+=4; return v
    n=u64(); idx_to_movie_id=np.frombuffer(data,dtype=np.uint32,count=n,offset=off).copy(); off+=n*4
    n=u64(); titles=[]
    for _ in range(n):
        l=u64(); titles.append(data[off:off+l].decode('utf-8',errors='replace')); off+=l
    n_users=u64(); user_ratings={}
    for _ in range(n_users):
        uid=u32(); nr=u64()
        rec=np.frombuffer(data,dtype=np.dtype([('idx','<u4'),('rating','<f4')]),count=nr,offset=off).copy(); off+=nr*8
        user_ratings[uid]=rec
    id_a_idx={int(mid):i for i,mid in enumerate(idx_to_movie_id)}
    return id_a_idx, titles, user_ratings

def cargar_artifacts(artifacts_dir):
    id_a_idx,titles,user_ratings = load_metadata(os.path.join(artifacts_dir,'metadata.bin'))
    num_movies=len(id_a_idx)
    # num_bits
    manifest=os.path.join(artifacts_dir,'l2h_manifest.json')
    if os.path.exists(manifest):
        num_bits=json.load(open(manifest))['num_bits']
    else:
        num_bits=65536
    num_words=num_bits//64
    mv=np.memmap(os.path.join(artifacts_dir,'movie_vectors.bin'),dtype=np.uint64,mode='r',shape=(num_movies,num_words))
    pc=np.memmap(os.path.join(artifacts_dir,'movie_popcounts.bin'),dtype=np.uint16,mode='r',shape=(num_movies,))
    return id_a_idx,mv,pc,num_movies,num_bits

# ---------- lógica recomendador (numpy, igual a evaluacion_final) ----------
def weight(r, modo='no_lineal'):
    if modo=='lineal': return float(r-3.0)
    if modo=='constante': return 1.0
    if r>3.0: return float((r-3.0)**1.8)
    if r<3.0: return -float((3.0-r)**2.5)
    return 0.0

def construir_perfil(watched_idx, watched_rat, movie_vectors, num_movies, num_bits, modo='no_lineal'):
    num_words=num_bits//64
    acc=np.zeros(num_bits,dtype=np.float32)
    vistas=np.zeros(num_movies,dtype=bool)
    for idx,r in zip(watched_idx, watched_rat):
        vistas[int(idx)]=True
        w=weight(float(r),modo)
        if w==0.0: continue
        words=movie_vectors[int(idx)]
        for wi in range(num_words):
            word=int(words[wi])
            while word:
                bit=word & -word
                pos=wi*64 + bit.bit_length()-1
                acc[pos]+=w
                word &= word-1
    perfil=np.packbits((acc>0).astype(np.uint8)[::-1].reshape(-1,8)[:,::-1].ravel())[::-1]
    # perfil as uint64 words
    perfil_u64 = np.frombuffer(perfil.tobytes(), dtype=np.uint64).copy()
    if len(perfil_u64) != num_words:
        perfil_u64 = np.zeros(num_words, dtype=np.uint64)
        packed = np.packbits((acc>0).astype(np.uint8))
        # simpler: pack manually
        perfil_u64 = np.zeros(num_words, dtype=np.uint64)
        bits01 = (acc>0).astype(np.uint8)
        for wi2 in range(num_words):
            block = bits01[wi2*64:(wi2+1)*64]
            val=np.uint64(0)
            for b in range(64):
                if block[b]: val |= (np.uint64(1)<<np.uint64(b))
            perfil_u64[wi2]=val
    return perfil_u64, vistas

def construir_perfil_fast(watched_idx, watched_rat, movie_vectors, num_movies, num_bits, modo='no_lineal'):
    num_words=num_bits//64
    acc=np.zeros(num_bits,dtype=np.float32)
    vistas=np.zeros(num_movies,dtype=bool)
    for idx,r in zip(watched_idx, watched_rat):
        vistas[int(idx)]=True
        w=weight(float(r),modo)
        if w==0.0: continue
        words=np.asarray(movie_vectors[int(idx)], dtype=np.uint64)
        for wi in range(num_words):
            word=np.uint64(words[wi])
            while word:
                lsb = word & (~word + np.uint64(1))
                pos = wi*64 + int(lsb.bit_length()-1)
                acc[pos]+=w
                word = word ^ lsb
    bits01=(acc>0).astype(np.uint8)
    perfil_u64=np.zeros(num_words,dtype=np.uint64)
    for wi in range(num_words):
        block=bits01[wi*64:(wi+1)*64]
        val=np.uint64(0)
        for b in range(64):
            if block[b]: val |= (np.uint64(1)<<np.uint64(b))
        perfil_u64[wi]=val
    return perfil_u64, vistas

def hamming_distances(movie_vectors, perfil_u64, num_words):
    # vectorized xor + popcount
    n=movie_vectors.shape[0]
    dist=np.zeros(n,dtype=np.uint32)
    for w in range(num_words):
        x=np.bitwise_xor(movie_vectors[:,w], perfil_u64[w])
        dist += np.unpackbits(x.view(np.uint8)).reshape(n,64).sum(axis=1).astype(np.uint32)
    return dist

def cargar_motor(lib_path='./libhamming.so'):
    lib = ctypes.CDLL(os.path.abspath(lib_path))
    if hasattr(lib,'recommend_for_user_nb'):
        fn = lib.recommend_for_user_nb
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_uint16),ctypes.POINTER(ctypes.c_float),ctypes.c_size_t,
                       ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_float),ctypes.c_size_t,
                       ctypes.c_float,ctypes.c_float,ctypes.c_uint32,
                       ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_float),ctypes.c_size_t]
        fn.restype=None
    else:
        fn = lib.recommend_for_user
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_uint16),ctypes.POINTER(ctypes.c_float),ctypes.c_size_t,
                       ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_float),ctypes.c_size_t,
                       ctypes.c_float,ctypes.c_float,ctypes.c_uint32,
                       ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_float)]
        fn.restype=None
    return lib, fn

def recomendar_engine(fn, mv, pc, popnorm, train_i, train_r, num_movies, num_bits, lam, seed):
    temperatura = TEMPERATURE_BASE * (65536/num_bits)
    wi=np.ascontiguousarray(train_i,dtype=np.uint32)
    wr=np.ascontiguousarray(train_r,dtype=np.float32)
    out_i=np.zeros(20,dtype=np.uint32); out_d=np.zeros(20,dtype=np.uint32); out_p=np.zeros(20,dtype=np.float32)
    def ptr(a,t): return a.ctypes.data_as(ctypes.POINTER(t))
    args=[ptr(np.ascontiguousarray(mv),ctypes.c_uint64), ptr(np.ascontiguousarray(pc),ctypes.c_uint16), ptr(np.ascontiguousarray(popnorm),ctypes.c_float),
          num_movies, ptr(wi,ctypes.c_uint32), ptr(wr,ctypes.c_float), len(wi),
          ctypes.c_float(temperatura), ctypes.c_float(lam), ctypes.c_uint32(seed),
          ptr(out_i,ctypes.c_uint32), ptr(out_d,ctypes.c_uint32), ptr(out_p,ctypes.c_float)]
    # detect nb
    try:
        fn(*args, ctypes.c_size_t(num_bits))
    except TypeError:
        fn(*args)
    return [int(x) for x in out_i]

# ---------- métricas (paper Sec 4.1) ----------
def metricas(recs, relevantes, popularidad, total_ratings, movie_vectors, num_bits):
    k=len(recs)
    if k==0:
        return dict(precision=0,recall=0,hit=0,ndcg=0,diversidad=0,novedad=0)
    hits=[1 if r in relevantes else 0 for r in recs]
    nrel=len(relevantes)
    precision=sum(hits)/k
    recall=sum(hits)/nrel if nrel else 0.0
    hit=1.0 if sum(hits)>0 else 0.0
    dcg=sum(h/np.log2(i+2) for i,h in enumerate(hits))
    idcg=sum(1/np.log2(i+2) for i in range(min(nrel,k)))
    ndcg=dcg/idcg if idcg>0 else 0.0
    # diversidad: distancia hamming media entre pares / num_bits
    if len(recs)>1:
        vecs=np.asarray(movie_vectors[recs],dtype=np.uint64)
        dists=[]
        nw=num_bits//64
        for i in range(len(recs)):
            for j in range(i+1,len(recs)):
                d=0
                for w in range(nw):
                    d+=int(bin(int(vecs[i,w]^vecs[j,w])).count('1'))
                dists.append(d/num_bits)
        diversidad=float(np.mean(dists))
    else:
        diversidad=0.0
    # novedad
    nov=[]
    for r in recs:
        p=popularidad.get(r,0)/max(1,total_ratings)
        nov.append(-np.log2(p) if p>0 else 0.0)
    novedad=float(np.mean(nov)) if nov else 0.0
    return dict(precision=precision,recall=recall,hit=hit,ndcg=ndcg,diversidad=diversidad,novedad=novedad)

# ---------- usuarios ----------
def muestrear_usuarios(ratings_path, id_a_idx, n=N_USUARIOS):
    # same as evaluacion_final
    longitudes = {}
    for bloque in pd.read_csv(ratings_path, usecols=['userId','movieId'], dtype={'userId':np.int32,'movieId':np.int32}, chunksize=4_000_000):
        u=bloque['userId'].to_numpy(); c=np.bincount(u)
        for uid,nv in enumerate(c):
            if nv: longitudes[uid]=longitudes.get(uid,0)+int(nv)
    elegibles=sorted(uid for uid,nv in longitudes.items() if 50<=nv<=2000)
    rng=np.random.default_rng(SEED)
    uids=set(int(u) for u in rng.choice(elegibles,size=min(n,len(elegibles)),replace=False))
    filas=[]
    for bloque in pd.read_csv(ratings_path,usecols=['userId','movieId','rating','timestamp'],
        dtype={'userId':np.int32,'movieId':np.int32,'rating':np.float32,'timestamp':np.int64},chunksize=4_000_000):
        b=bloque[bloque['userId'].isin(uids)]
        if len(b): filas.append(b.to_numpy())
    data=np.concatenate(filas); data=data[np.argsort(data[:,0],kind='stable')]
    usuarios={}; popularidad={}
    for uid in sorted(uids):
        rows=data[data[:,0]==uid]; rows=rows[np.argsort(rows[:,3],kind='stable')]
        idxs=np.array([id_a_idx.get(int(m),-1) for m in rows[:,1]],dtype=np.int64)
        ok=idxs>=0; idxs,rat=idxs[ok],rows[ok,2].astype(np.float32)
        if len(idxs)<30: continue
        corte=max(1,int(len(idxs)*(1-FRACCION_TEST)))
        train_i,train_r=idxs[:corte],rat[:corte]
        test_i,test_r=idxs[corte:],rat[corte:]
        relevantes=set(int(m) for m,r in zip(test_i,test_r) if r>=RELEVANCIA_MIN)
        if not relevantes: continue
        usuarios[uid]=(train_i,train_r,test_i,test_r,relevantes)
        for m in train_i: popularidad[int(m)]=popularidad.get(int(m),0)+1
    return usuarios,popularidad

def eval_config(name, artifacts_dir, usuarios, popularidad, total_ratings, lam=POPULARITY_WEIGHT, modo='no_lineal', lib_path='./libhamming.so'):
    id_a_idx,mv,pc,num_movies,num_bits = cargar_artifacts(artifacts_dir)
    mv_arr = np.ascontiguousarray(mv, dtype=np.uint64)
    pc_arr = np.ascontiguousarray(pc, dtype=np.uint16)
    pool = int(np.count_nonzero(pc_arr))
    popnorm = np.zeros(num_movies,dtype=np.float64)
    for idx,cnt in popularidad.items():
        if idx < num_movies: popnorm[idx]=cnt
    mx=popnorm.max()
    if mx>0: popnorm=np.log1p(popnorm)/np.log1p(mx)
    popnorm=np.ascontiguousarray(popnorm.astype(np.float32))
    lib, fn = cargar_motor(lib_path)
    rows=[]; cov=set()
    for i,(uid,(ti,tr,_,_,relevantes)) in enumerate(usuarios.items(),1):
        recs=recomendar_engine(fn, mv_arr, pc_arr, popnorm, ti, tr, num_movies, num_bits, lam, seed=SEED+uid)
        m=metricas(recs,relevantes,popularidad,total_ratings,mv_arr,num_bits)
        rows.append(m); cov.update(recs)
        if i%100==0: print(f"   {name}: {i}/{len(usuarios)}")
    out={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out['cobertura']=len(cov)/pool if pool else 0.0
    out['n_users']=len(rows); out['num_bits']=num_bits; out['pool']=pool
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='ml-32m')
    ap.add_argument('--out',default='resultados_l2h')
    ap.add_argument('--lib',default='./libhamming.so')
    args=ap.parse_args()
    os.makedirs(args.out,exist_ok=True)

    # use original artifacts to get id mapping for user sampling
    id_a_idx,_,_,num_movies,num_bits0 = cargar_artifacts('artifacts')
    print('Cargando usuarios...')
    usuarios,popularidad = muestrear_usuarios(os.path.join(args.data,'ratings.csv'), id_a_idx)
    total_ratings=sum(popularidad.values())
    print(f'Usuarios: {len(usuarios)}')

    configs = [
        ('MurmurHash 65536 (baseline)', 'artifacts', POPULARITY_WEIGHT),
        ('PCAH 256 + pop (L2H)', 'artifacts_l2h_256', POPULARITY_WEIGHT),
        ('PCAH 512 + pop (L2H)', 'artifacts_l2h_512', POPULARITY_WEIGHT),
        ('PCAH 256 solo contenido (L2H)', 'artifacts_l2h_256', 0.0),
        ('PCAH 512 solo contenido (L2H)', 'artifacts_l2h_512', 0.0),
    ]
    results=[]
    for name,adir,lam in configs:
        if not os.path.exists(adir):
            print(f'SALTANDO {name}: no existe {adir}')
            continue
        print(f'Evaluando {name}...')
        r=eval_config(name,adir,usuarios,popularidad,total_ratings,lam=lam,lib_path=args.lib)
        r['config']=name; r['lambda']=lam
        results.append(r)
        print(f"  P@20={r['precision']*100:.2f}% R@20={r['recall']*100:.2f}% HR@20={r['hit']*100:.2f}% NDCG@20={r['ndcg']*100:.2f}% div={r['diversidad']*100:.2f}% nov={r['novedad']:.2f} cov={r['cobertura']*100:.2f}%")

    # save
    cols=['config','num_bits','lambda','n_users','precision','recall','hit','ndcg','diversidad','novedad','cobertura']
    import csv
    with open(os.path.join(args.out,'evaluacion_l2h.csv'),'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for r in results: w.writerow({c:r.get(c,'') for c in cols})
    with open(os.path.join(args.out,'evaluacion_l2h.md'),'w',encoding='utf-8') as f:
        f.write('# Evaluación end-to-end L2H vs baseline\n\n')
        f.write('Métricas paper Sec. 4.1: Recall@20, NDCG@20, HR@20. Adicionales: P@20, diversidad, novedad, cobertura.\n\n')
        f.write(f'Protocolo: split temporal 80/20, relevante si rating>=4.0, n={len(usuarios)} usuarios (seed={SEED}).\n\n')
        f.write('| Configuración | bits | λ | P@20 | R@20 | HR@20 | NDCG@20 | Div | Nov | Cov |\n')
        f.write('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
        for r in results:
            f.write(f"| {r['config']} | {r['num_bits']} | {r['lambda']} | {r['precision']*100:.2f}% | {r['recall']*100:.2f}% | {r['hit']*100:.2f}% | {r['ndcg']*100:.2f}% | {r['diversidad']*100:.2f}% | {r['novedad']:.2f} | {r['cobertura']*100:.2f}% |\n")
    with open(os.path.join(args.out,'evaluacion_l2h.json'),'w',encoding='utf-8') as f:
        json.dump(results,f,indent=2,ensure_ascii=False)
    print('Guardado en',args.out)

if __name__=='__main__':
    main()
