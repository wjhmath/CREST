from pathlib import Path
from collections import Counter
import h5py,sys,gzip,json, numpy as np,pandas as pd
from scipy.sparse import csr_matrix,csc_matrix
root=Path('/home/liyang/BioJiaheWang/RARECELL')
out=Path(sys.argv[1]);report={}
def values(x):
    if isinstance(x,h5py.Group):
        cat=values(x['categories']); codes=x['codes'][:]
        return np.array([cat[i] if i>=0 else '' for i in codes],dtype=object)
    return x.asstr()[:] if x.dtype.kind in 'SO' else x[:].astype(str)
def idx(h,k):
    return values(h[k][h[k].attrs['_index']])
name='GSE103354'
raw='data/yuanshi/GSE103354_Trachea_droplet_UMIcounts.txt.gz';hp='data/chuli/GSE103354.h5ad'
with h5py.File(root/hp,'r') as h,gzip.open(root/raw,'rt') as fh:
    cells=idx(h,'obs');genes=idx(h,'var'); labels=values(h['obs']['cell_type'])
    header=fh.readline().rstrip('\r\n').split('\t')
    same_ids=np.array_equal(header,cells);origcol=values(h['obs']['original_name']);origmatches=int((origcol==np.array(header)).sum())
    lmatches=int((labels==np.array([s.rsplit('_',1)[-1] for s in header])).sum())
    assert same_ids
    vector=[];gcur=[];n=0;diff=0;gdiff=0
    def compare():
        global n,diff,gdiff
        a=np.stack(vector,axis=1);source=h['X'][:,n:n+len(gcur)]
        if source.shape!=a.shape:raise ValueError('matrix shape')
        diff+=int(np.count_nonzero(a!=source));gdiff+=int(np.count_nonzero(genes[n:n+len(gcur)]!=np.array(gcur)));n+=len(gcur);vector.clear();gcur.clear()
    for line in fh:
        gene,nums=line.rstrip('\r\n').split('\t',1)
        gcur.append(gene);vector.append(np.fromstring(nums,dtype=np.float64,sep='\t'))
        if len(gcur)==256:compare()
    if gcur:compare()
    assert n==len(genes)
    report[name]=dict(raw=raw,processed=hp,shape=list(h['X'].shape),cell_ids_in_order=same_ids,raw_gene_name_mismatches=gdiff,compared_matrix_entries=int(len(cells)*n),numerical_mismatches=diff,raw_header_suffix_label_matches=lmatches,raw_header_matching_original_name=origmatches)
print(name,report[name],flush=True)
def sparse(g,lo,hi):
    ip=g['indptr'][lo:hi+1];a=int(ip[0]);b=int(ip[-1])
    return csr_matrix((g['data'][a:b],g['indices'][a:b],ip-ip[0]),shape=(hi-lo,int(g.attrs['shape'][1])))
for src,target in [('GSE164378','GSE164378_refined'),('GSE159115','GSE159115_normal'),('GSE194122_BMMC','GSE194122_PBMC_Bench_3')]:
    p='data/chuli/'+src+'.h5ad';q='data/chuli/'+target+'.h5ad'
    with h5py.File(root/p,'r') as a,h5py.File(root/q,'r') as b:
        aa=idx(a,'obs');bb=idx(b,'obs'); vv=np.array_equal(idx(a,'var'),idx(b,'var')); pos=pd.Index(aa).get_indexer(bb)
        re={'parent':p,'child':q,'parent_cells':len(aa),'child_cells':len(bb),'gene_axis_exact':bool(vv),'child_ids_in_parent':int(np.sum(pos>=0)),'retained_order':bool((np.diff(pos)>0).all())}
        if (pos>=0).all() and vv and (np.diff(pos)>0).all() and a['X'].attrs.get('encoding-type')=='csr_matrix' and b['X'].attrs.get('encoding-type')=='csr_matrix':
            diff=0
            for start in range(0,len(bb),256):
                stop=min(start+256,len(bb));use=pos[start:stop];lo=int(use[0]);hi=int(use[-1])+1
                older=sparse(a['X'],lo,hi)[use-lo];newer=sparse(b['X'],start,stop)
                diff+=int((older!=newer).nnz)
            re['all_retained_matrix_unequal_entries']=diff
        if (pos>=0).all() and vv and a['X'].attrs.get('encoding-type')==b['X'].attrs.get('encoding-type')=='csc_matrix':
            def column_slice(g,lo,hi):
                ip=g['indptr'][lo:hi+1];left=int(ip[0]);right=int(ip[-1])
                return csc_matrix((g['data'][left:right],g['indices'][left:right],ip-ip[0]),shape=(int(g.attrs['shape'][0]),hi-lo))
            diff=0
            ncols=len(idx(a,'var'))
            for lo in range(0,ncols,256):
                hi=min(ncols,lo+256)
                diff+=int((column_slice(a['X'],lo,hi)[pos,:]!=column_slice(b['X'],lo,hi)).nnz)
            re['all_retained_matrix_unequal_entries']=diff
        if (pos>=0).all():
            v=values(a['obs']['cell_type']);w=values(b['obs']['cell_type'])
            miss=np.ones(len(aa),bool);miss[pos]=False
            re['retained_label_disagreements']=int(np.count_nonzero(v[pos]!=w))
            re['removed_label_counts']={str(k):int(c) for k,c in Counter(v[miss]).most_common()}
            re['retained_label_changes']={f'{k[0]} -> {k[1]}':int(c) for k,c in Counter(zip(v[pos][v[pos]!=w],w[v[pos]!=w])).most_common()}
        report[target]=re
        print(target,{k:v for k,v in re.items() if not isinstance(v,dict)},flush=True)
from scipy.io import mmread
raw_folder=root/'data/yuanshi/PBMC3k/filtered_gene_bc_matrices/hg19'
with h5py.File(root/'data/chuli/PBMC3k.h5ad') as f:
    bars=(raw_folder/'barcodes.tsv').read_text().splitlines()
    geneids=[l.split('\t')[0] for l in (raw_folder/'genes.tsv').read_text().splitlines()]
    pos=pd.Index(bars).get_indexer(idx(f,'obs'));assert (pos>=0).all()
    rawmat=mmread(str(raw_folder/'matrix.mtx')).tocsr().T.tocsr()[pos,:]
    final=sparse(f['X'],0,len(pos))
    assert np.array_equal(geneids,values(f['var']['gene_ids']))
    report['PBMC3k']={'raw_dir':str(raw_folder.relative_to(root)), 'raw_cell_count':len(bars),'final_cell_count':len(pos),'genes_in_order':len(geneids), 'all_final_cells_in_raw':True,'retained_matrix_unequal_entries':int((rawmat!=final).nnz)}
(out/'real_critical_pairs.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
