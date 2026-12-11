import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42})
d=pd.read_csv('results/v16/fig4_input.csv')
cats=[('Hepatocyte','Hepatocyte','#E69F00'),('Cholangiocyte','Cholangiocyte','#56B4E9'),('Endothelial','Endothelial','#009E73'),('T_NK','T/NK','#CC79A7'),('Kupffer','Kupffer/Mac.','#0072B2'),('Stellate','Stellate/Fib.','#D55E00'),('B_Plasma','B/Plasma','#7F7F7F'),('Other','Other','#D9D9D9')]
rows=[]
lab={'Govaere2020':'Govaere','Moylan2014':'Moylan','Pantano2021':'Pantano','Random_null_mean':'Random'}
for sig in ['Govaere2020','Moylan2014','Pantano2021','Random_null_mean']:
    for c,cl in [('GSE202379','Disc.'),('GSE244832','Repl.')]:
        rows.append((sig,c,cl))
fig,ax=plt.subplots(figsize=(3.5,2.3))
y=0; ys=[]; ticks=[]
for i,(sig,c,cl) in enumerate(rows):
    r=d[(d.cohort==c)&(d.row==sig)].iloc[0]
    left=0
    for k,_,col in cats:
        ax.barh(y,r[k]*100,left=left,color=col,height=0.8,edgecolor='white',linewidth=0.3)
        left+=r[k]*100
    cs=r.chol_stel*100
    if sig!='Random_null_mean':
        p=round(r.p_chol_stel*10001)/10001
        ps='p<0.001' if p<0.001 else (f'p={p:.2f}' if p>=0.1 else f'p={p:.3f}')
        txt=f'{cs:.0f}%  {r.fold:.1f}x  {ps}'
    else:
        txt=f'{cs:.0f}%'
    ax.text(101.5,y,txt,va='center',fontsize=7)
    ys.append(y); ticks.append(f'{lab[sig]} {cl}')
    y+= 1 if cl=='Disc.' else 1.6
ax.set_yticks(ys); ax.set_yticklabels(ticks); ax.invert_yaxis()
ax.set_xlim(0,100); ax.set_xlabel('Share of bulk (pseudobulk) signal (%)')
ax.text(101.5,-1.0,'C+S  fold  p',fontsize=7,style='italic',va='center')
for s in ['top','right']: ax.spines[s].set_visible(False)
h=[plt.Rectangle((0,0),1,1,color=col) for _,_,col in cats]
fig.legend(h,[n for _,n,_ in cats],ncol=4,fontsize=7,frameon=False,loc='lower center',bbox_to_anchor=(0.5,0.0),handlelength=1,columnspacing=0.6,handletextpad=0.4)
plt.subplots_adjust(left=0.255,right=0.665,top=0.93,bottom=0.31)
import os; os.makedirs('figures', exist_ok=True); fig.savefig('figures/Fig4.pdf'); fig.savefig('figures/Fig4.png', dpi=300)
