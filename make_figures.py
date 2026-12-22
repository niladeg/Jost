"""Regenerate submission figures from reference JSON; no spectral solver is rerun."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
j=json.loads((BASE/'jost-results.json').read_text())
e=json.loads((BASE/'escape-spectrum-results.json').read_text())
out=BASE/'figures'; out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':6.5,'font.family':'serif','pdf.fonttype':42})
def save(fig,name):
 fig.savefig(out/(name+'.pdf'),bbox_inches='tight',metadata={'Creator':'Matplotlib','Author':''})
 fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(2,1,figsize=(3.35,3.5),layout='constrained')
r=j['resonances'];ax[0].scatter([v['kr'] for v in r],[-v['gamma_k'] for v in r],marker='x',color='black')
for i,v in enumerate(r): ax[0].annotate(str(i+1),(v['kr'],-v['gamma_k']),xytext=(4,3),textcoords='offset points')
ax[0].axhline(0,color='.6',lw=.6);ax[0].set(xlabel=r'$\mathrm{Re}\,k$',ylabel=r'$\mathrm{Im}\,k$',title='(a) Outgoing poles: double delta barrier')
k=np.linspace(.01,6.5,10000);g=8.;a=1.
t=(2j*k)**2/((2j*k-g)**2-g*g*np.exp(4j*k*a))
ax[1].plot(k*k,abs(t)**2,color='black',lw=1)
ax[1].axhline(.5,color='.5',ls=':',lw=.8)
for v in r:ax[1].plot([v['k_left']**2,v['k_right']**2],[.5,.5],'o',ms=2,color='tab:blue')
ax[1].set(xlabel=r'$E=k^2$',ylabel=r'$|t|^2$',ylim=(0,1.08),title='(b) Transmission and half-height crossings')
save(fig,'scattering')
fig,ax=plt.subplots(figsize=(3.35,2.2),layout='constrained')
x=np.linspace(-2.03,1.12,700);ax.plot(x,(x*x-1)**2/4,'k')
for val,lab,style in [(-2,r'$r=-2$ (reflecting)','--'),(0,r'$b=0$ (absorbing)',':'),(1,r'$b=1$ (absorbing)','-.')]:ax.axvline(val,label=lab,ls=style,lw=1)
ax.scatter([-1,0,1],[0,.25,0],color='k',s=12)
ax.set(xlabel='$x$',ylabel='$V(x)$',ylim=(-.08,.7));ax.legend(loc='upper center',frameon=False)
save(fig,'geometry')
fig,ax=plt.subplots(2,1,figsize=(3.35,3.3),layout='constrained')
for b,mark in [(0,'o'),(1,'s')]:
 rows=sorted([v for v in e['rows'] if v['b']==b],key=lambda v:v['D'])
 D=np.array([v['D'] for v in rows]);l=np.array([v['lambda_green_extrapolated'] for v in rows])
 ax[0].semilogy(1/D,l,mark+'-',ms=3,label=f'$b={b}$')
 ax[1].semilogy(D,[v['spectral_ratio'] for v in rows],mark+'-',ms=3,label=f'$b={b}$')
ax[0].set(xlabel='$1/D$',ylabel=r'$\lambda_1$',title='(a) Principal escape rate');ax[0].legend(frameon=False)
ax[1].set(xlabel='$D$',ylabel=r'$\lambda_2/\lambda_1$',title='(b) Separation from the second mode');ax[1].legend(frameon=False)
save(fig,'spectrum')
fig,ax=plt.subplots(2,1,figsize=(3.35,3.3),layout='constrained')
for b,mark in [(0,'o'),(1,'s')]:
 rows=sorted([v for v in j['mfpt'] if v['b']==b],key=lambda v:v['D'])
 ax[0].plot([v['D'] for v in rows],[v['ratio_to_kramers'] for v in rows],mark+'-',ms=3,label=f'$b={b}$')
x=np.linspace(0,.1,100);ax[0].plot(x,1+1.5*x,'k:',label='$1+3D/2$');ax[0].legend(frameon=False)
ax[0].set(xlabel='$D$',ylabel=r'$\tau/T_K$',title='(a) Symmetric quartic: MFPT correction')
for series,mark in zip(e['tilted_quartic'],['o','s']):
 rows=series['rows'];eta=series['epsilon'];C=rows[0]['predicted_coefficient']
 # Sign-normalized to compare convergence on one readable scale.
 ax[1].plot([np.sqrt(v['D']) for v in rows],[np.sign(C)*v['coefficient_richardson'] for v in rows],mark+'-',ms=3,label=rf'$\eta={eta:+.1f}$')
ax[1].axhline(abs(C),color='k',ls=':',label=r'$|C_\eta|$')
ax[1].set(xlabel=r'$\sqrt{D}$',ylabel=r'$\mathrm{sgn}(\eta)(R-1)/\sqrt{D}$',title=r'(b) Tilted quartic: $R=\tau_b/(2\tau_{x_s})$');ax[1].legend(frameon=False)
save(fig,'corrections')
print('Generated four PDF figures and PNG previews from reference data.')
