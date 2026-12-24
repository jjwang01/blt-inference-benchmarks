"""Regenerate assets/*.png for RESULTS.md. Numbers are the measured
values recorded in bench_results.jsonl / quality_results*.json /
serving*_results.json; see RESULTS.md for methodology."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'figure.dpi':150,'font.size':10})
BLT='#4f46e5'; LL='#059669'

fig,axes=plt.subplots(1,2,figsize=(10,3.6))
for ax,title,blt,ll in [
 (axes[0],'BLT-1B vs Llama-3.2-1B (batch-1 decode B/s)',
  [('HF naive\n(no cache)',30.6),('Cached\nprototype',41.8),('Compiled\nsubmodules',72.9),('Static graph\n(phase 1)',180),('Split graph\n(phase 2)',228)],936),
 (axes[1],'BLT-7B vs Llama-3.1-8B (batch-1 decode B/s)',
  [('HF naive',14.6),('Cached',41.7),('Static graph\n(phase 1)',101),('Split graph\n(phase 2)',120)],167)]:
    x=np.arange(len(blt)); ax.bar(x,[v for _,v in blt],color=BLT)
    ax.axhline(ll,color=LL,ls='--',lw=2,label=f'Llama graphed ({ll} B/s)')
    for i,(_,v) in enumerate(blt): ax.text(i,v*1.03,f'{v:g}',ha='center',fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([k for k,_ in blt],fontsize=8)
    ax.set_title(title,fontsize=10); ax.legend(fontsize=8); ax.set_ylim(0,ll*1.15)
fig.tight_layout(); fig.savefig('assets/decode_progression.png'); plt.close(fig)

slices=['WikiText','Noised','Code','Japanese','Spanish','Arabic']
b1=[1.185,1.590,0.961,1.608,1.165,1.264]; l1=[0.998,1.451,0.611,1.024,0.900,0.872]
b7=[0.981,1.343,0.890,1.456,0.941,1.114]; l7=[0.826,1.203,0.543,0.843,0.750,0.691]
fig,axes=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
for ax,title,b,l in [(axes[0],'1B pair BPB (lower better)',b1,l1),(axes[1],'7B pair BPB (lower better)',b7,l7)]:
    x=np.arange(len(slices)); w=0.38
    ax.bar(x-w/2,b,w,color=BLT,label='BLT'); ax.bar(x+w/2,l,w,color=LL,label='Llama')
    ax.set_xticks(x); ax.set_xticklabels(slices,rotation=30,ha='right',fontsize=8)
    ax.set_title(title,fontsize=10); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('assets/bpb.png'); plt.close(fig)

fig,ax=plt.subplots(figsize=(7,3.6))
labels=['B1','B8 agg','B32 agg']; blt=[228,808,2540]; ll=[936,7280,23230]
x=np.arange(3); w=0.38
ax.bar(x-w/2,blt,w,color=BLT,label='BLT-1B best'); ax.bar(x+w/2,ll,w,color=LL,label='Llama-3.2-1B best')
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(labels)
for i,(a,b) in enumerate(zip(blt,ll)):
    ax.text(i-w/2,a*1.1,str(a),ha='center',fontsize=8); ax.text(i+w/2,b*1.1,str(b),ha='center',fontsize=8)
ax.set_title('Decode throughput B/s, best path each (log scale)'); ax.legend()
fig.tight_layout(); fig.savefig('assets/batched_throughput.png'); plt.close(fig)

fig,ax=plt.subplots(figsize=(7,3.6))
th=[0.5,0.75,1,1.5,2]
ax.plot(th,[1.170,1.166,1.169,1.199,1.357],'o-',color=BLT,label='BLT-1B BPB')
ax.plot(th,[0.979,0.983,0.992,1.037,1.185],'s-',color='#7c3aed',label='BLT-7B BPB')
ax.axhline(0.998,color=LL,ls='--',label='Llama-1B BPB'); ax.axhline(0.826,color=LL,ls=':',label='Llama-8B BPB')
ax.set_xlabel('Entropy threshold (x default 1.335)'); ax.set_ylabel('WikiText BPB')
ax.set_title('Theta sweep: quality vs patching threshold'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('assets/theta_sweep.png'); plt.close(fig)
print('charts done')
