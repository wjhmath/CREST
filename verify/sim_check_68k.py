import csv, gzip,hashlib,json,sys,tarfile
from pathlib import Path
import numpy as np,pandas as pd,h5py
from scipy import sparse
from anndata.utils import make_index_unique
root=Path('/home/liyang/BioJiaheWang/RARECELL')
out=Path(sys.argv[1]); raw=root/'data/yuanshi/68kPBMC'; directory=raw/'filtered_matrices_mex/hg19'; matrix=directory/'matrix.mtx'; names=directory/'genes.tsv'; bars=directory/'barcodes.tsv'; labels=raw/'zheng17_bulk_lables.txt'; archive=raw/'fresh_68k_pbmc.tar.gz'; processed=root/'data/chuli/68kPBMC.h5ad'
def digest(stream):
    h=hashlib.sha256()
    for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def hashpath(p):
    with p.open('rb') as f:return digest(f)
def sread(node):
    if isinstance(node,h5py.Group):return node['categories'].asstr()[:][node['codes'][:]]
    return node.asstr()[:]
raw_hash={p.name:hashpath(p) for p in (matrix,names,bars)}
members={}
with tarfile.open(archive,mode='r|gz') as f:
    for member in f:
        name=Path(member.name).name
        if member.isreg() and name in raw_hash:
            with f.extractfile(member) as buf:members[name]={"member":member.name,"sha256":digest(buf)}
assert len(members)==3 and all(members[k]['sha256']==v for k,v in raw_hash.items())
with h5py.File(processed) as f:
    x=f['X']; A=sparse.csc_matrix((x['data'][:],x['indices'][:],x['indptr'][:]),shape=tuple(x.attrs['shape'])).tocsr()
    obs=sread(f['obs/_index']);otypes=sread(f['obs/cell_type']); var=sread(f['var/_index'])
barcodes=bars.read_text().splitlines();gene_rows=list(csv.reader(names.open(),delimiter='\t'))
gidx=make_index_unique(pd.Index([r[1] for r in gene_rows]))
lbl=pd.read_csv(labels,header=None,names=['type'])['type'].astype(str)
labels_match=len(lbl)==len(obs) and np.array_equal(lbl.values,otypes)
bars_ok=np.array_equal(barcodes,obs);genes_ok=np.array_equal(gidx.values,var)
skip=0
with matrix.open() as f:
    for line in f:
        skip+=1
        if not line.startswith('%'):
            n_genes,n_cells,nnz=map(int,line.split());break
assert A.shape==(n_cells,n_genes) and A.nnz==nnz
seen=diff=dup=0;cross_dup=False;last_cell=-1;edge_genes=set();sorted_cell=True
for b in pd.read_csv(matrix,sep=r'\s+',skiprows=skip,header=None,names=['g','c','v'],dtype={'g':'int32','c':'int32','v':'float32'},chunksize=400000):
    g=b['g'].to_numpy()-1;c=b['c'].to_numpy()-1;v=b['v'].to_numpy()
    assert min(c)>=0 and max(c)<n_cells and min(g)>=0 and max(g)<n_genes
    old=np.asarray(A[c,g]).ravel()
    diff+=int(np.count_nonzero(old!=v));seen+=len(c)
    keys=c.astype(np.int64)*n_genes+g
    dup+=len(keys)-len(np.unique(keys))
    sorted_cell &= bool((np.diff(c)>=0).all()) and c[0]>=last_cell
    first=int(c[0]);last=int(c[-1])
    if first==last_cell and edge_genes.intersection(g[c==first]):cross_dup=True
    new_tail=set(g[c==last])
    if first==last==last_cell:new_tail.update(edge_genes)
    last_cell=last;edge_genes=new_tail
info={"raw_archive":str(archive.relative_to(root)),"raw_archive_sha256":hashpath(archive),"tar_members":members,"extracted_paths":{p.name:str(p.relative_to(root)) for p in (matrix,names,bars)},"extracted_raw_sha256":raw_hash,"label_path":str(labels.relative_to(root)),"label_sha256":hashpath(labels),"processing_script":"process/process_68kPBMC_scvelo.py","processing_script_sha256":hashpath(root/'process/process_68kPBMC_scvelo.py'),"preserved_68k_h5ad":str(processed.relative_to(root)),"preserved_68k_h5ad_sha256":hashpath(processed),"cell_count":n_cells,"gene_count":n_genes,"raw_mtx_entries":nnz,"H5AD_stored_entries":A.nnz,"compared_entries":seen,"value_mismatches":diff,"matrix_cells_monotonic":bool(sorted_cell),"within_chunk_duplicate_coordinates":int(dup),"cross_chunk_duplicate_coordinates":bool(cross_dup),"barcode_order_matches":bool(bars_ok),"gene_symbols_after_make_unique_match":bool(genes_ok),"all_original_label_rows_match":bool(labels_match)}
(out/'sim_source_68k.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
print({k:v for k,v in info.items() if not isinstance(v,dict) and 'sha' not in k})
