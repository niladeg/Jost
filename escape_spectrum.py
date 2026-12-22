"""Principal escape eigenvalues: positive Green operator and independent RK4 shooting.
Requires NumPy only. Reflecting r=-2, absorbing b=0 or 1; V=(x*x-1)^2/4.
Eigenvalues use the backward generator, isospectral to transformed H.
"""
import json, math, sys, platform
from pathlib import Path
import numpy as np

def require(ok,message):
    if not ok: raise RuntimeError(message)

def uniform_grid(lo,hi,n,dtype=np.longdouble):
    # Construct in the requested arithmetic, including endpoints and step.
    lo=dtype(str(lo));hi=dtype(str(hi));h=(hi-lo)/dtype(n)
    x=lo+np.arange(n+1,dtype=dtype)*h;x[-1]=hi
    return x,h

def cumtrap(v,h):
    return np.r_[0.,np.cumsum((v[:-1]+v[1:])*(h/2))]

def green(D,b,n,dtype=np.longdouble):
    x,h=uniform_grid(-2,b,n,dtype);D=dtype(str(D));V=(x*x-1)**2/4
    w=np.exp(-V/D);a=np.exp((V-.25)/D)/D
    def apply(f):
        g=a*cumtrap(w*f,h)
        return cumtrap(g[::-1],h)[::-1]
    u=np.ones(n+1);u[-1]=0
    for it in range(10000):
        z=apply(u);rho=z[0];v=z/rho
        if np.max(abs(v-u))<2e-13:break
        u=v
    else:raise RuntimeError('power iteration did not converge')
    u=v;res=float(np.max(abs(apply(u)/rho-u)))
    scaled_tau=apply(np.ones(n+1));tau=scaled_tau*np.exp(dtype('.25')/D)
    j=round(n/(b+2));require(abs(float(x[j])+1)<1e-12,'x0 not on mesh')
    mfpt=float(tau[j]);lam=np.exp(-dtype('.25')/D)/rho
    return {'lambda':float(lam),'mfpt':mfpt,'lambda_tau':float(scaled_tau[j]/rho),'correction':float(scaled_tau[j]/rho-1),'iterations':it+1,'residual':res}

def shoot(D,b,scaled,n,details=False):
    # u(-2)=1,u'(-2)=0. u(b)=0 is the reflecting/absorbing determinant.
    # u is a backward eigenfunction. Transformed mode is exp(-V/(2D))*u.
    lam=scaled*math.exp(-.25/D);h=(b+2)/n;x=-2.;u=1.;v=0.
    def acc(x,u,v):return ((x*x*x-x)*v-lam*u)/D
    minimum=1.
    for i in range(n):
        a=acc(x,u,v);v2=v+h*a/2;u2=u+h*v/2
        aa=acc(x+h/2,u2,v2);v3=v+h*aa/2;u3=u+h*v2/2
        ab=acc(x+h/2,u3,v3);v4=v+h*ab;u4=u+h*v3
        ac=acc(x+h,u4,v4)
        u+=h*(v+2*v2+2*v3+v4)/6;v+=h*(a+2*aa+2*ab+ac)/6;x=-2+(i+1)*h
        if i<n-1:minimum=min(minimum,u)
    return (u,minimum) if details else u

def root(D,b,estimate,n):
    scale=math.exp(.25/D);lo=.9*estimate*scale;hi=1.1*estimate*scale
    fl=shoot(D,b,lo,n);fh=shoot(D,b,hi,n)
    require(fl>0 and fh<0,'shooting bracket failed')
    z=lo
    for iteration in range(60):
        z=(lo*fh-hi*fl)/(fh-fl)
        if not lo<z<hi:z=(lo+hi)/2
        f=shoot(D,b,z,n)
        if abs(f)<3e-14:break
        if f>0:lo,fl=z,f
        else:hi,fh=z,f
        if hi-lo<1e-14*max(abs(z),1e-8):break
    f,m=shoot(D,b,z,n,True)
    require(m>100*max(abs(f),np.finfo(float).eps),'shooting positivity margin too small')
    return z/scale,abs(f),m

def sturm_eigenvalue(D,b,n,index=2,flat=False,slope=None):
    # Mass-lumped linear finite elements for H, natural Robin at r,
    # Dirichlet at b. Count eigenvalues by an LDL Sturm recurrence.
    h=(b+2)/n;x=-2+np.arange(n)*h
    vp=x**3-x;U=vp**2/(4*D)-(3*x*x-1)/2
    if flat: U=np.zeros(n)
    if slope is not None: U=np.full(n,slope*slope/(4*D))
    diag=2*D/h**2+U;diag[0]-=(slope if slope is not None else (0 if flat else -6))/h
    offsq=np.full(n-1,(D/h**2)**2);offsq[0]*=2
    def count(lam):
        q=diag[0]-lam;num=int(q<0)
        for i in range(1,n):
            if abs(q)<1e-280:q=-1e-280
            q=diag[i]-lam-offsq[i-1]/q;num+=int(q<0)
        return num
    lo,hi=0.,32.
    require(count(lo)<index and count(hi)>=index,'Sturm eigenvalue bracket failed')
    for _ in range(48):
        mid=(lo+hi)/2
        if count(mid)<index:lo=mid
        else:hi=mid
    return (lo+hi)/2

def tilted_mfpt(D,epsilon,n):
    roots=sorted(float(z.real) for z in np.roots([1.,0.,-1.,epsilon]) if abs(z.imag)<1e-12)
    require(len(roots)==3,'tilted potential must have three stationary points')
    epsilon=np.longdouble(str(epsilon));D=np.longdouble(str(D))
    refined=[]
    for seed in roots:
        z=np.longdouble(str(seed))
        for _ in range(12):z-= (z*z*z-z+epsilon)/(3*z*z-1)
        require(abs(z*z*z-z+epsilon)<100*np.finfo(np.longdouble).eps,'tilted stationary root')
        refined.append(z)
    xa,xs,xb=refined
    V=lambda x:(x*x-1)**2/4+epsilon*x
    # Exact endpoints for the starting minimum and saddle avoid O(h) cut errors.
    segments=[uniform_grid(lo,hi,n,np.longdouble)[0] for lo,hi in [(-2,xa),(xa,xs),(xs,xb)]]
    x=np.concatenate([segments[0],segments[1][1:],segments[2][1:]])
    h=np.diff(x);v=V(x)
    logw=-(v-V(xa))/D
    logareas=np.logaddexp(logw[:-1],logw[1:])+np.log(h/2)
    loginner=np.r_[-np.inf,np.logaddexp.accumulate(logareas)]
    integrand=np.exp((v-V(xs))/D+loginner-np.log(D))
    area=(integrand[:-1]+integrand[1:])*h/2
    top=np.sum(area[n:2*n]);beyond=np.sum(area[n:])
    ratio=float(beyond/(2*top))
    curvature=1-3*xs*xs
    prediction=(6*xs)*math.sqrt(2)/(3*math.sqrt(math.pi)*curvature**1.5)
    return dict(D=float(D),epsilon=float(epsilon),xa=float(xa),xs=float(xs),b=float(xb),
        barrier=float(V(xs)-V(xa)),scaled_top=float(top),scaled_beyond=float(beyond),ratio_beyond_to_twice_top=ratio,
        sqrtD_coefficient=(ratio-1)/math.sqrt(D),predicted_coefficient=float(prediction))

def tilted_validation():
    result=[]
    for epsilon in [.1,-.1]:
        rows=[]
        for D in [.003,.0015,.00075,.000375,.0001875,.0001,.00005]:
            meshes=[tilted_mfpt(D,epsilon,n) for n in [3000,6000,12000]]
            ratios=[r['ratio_beyond_to_twice_top'] for r in meshes]
            ext=[(4*ratios[i+1]-ratios[i])/3 for i in range(2)]
            delta=abs(ext[1]-ext[0])/math.sqrt(D)
            require(delta<1e-7,'tilted extrapolated coefficient refinement')
            row=meshes[-1]|{'ratio_richardson':ext[-1],'coefficient_richardson':(ext[-1]-1)/math.sqrt(D),
                  'mesh_relative_change':abs(ratios[-1]/ratios[-2]-1),
                  'coefficient_extrapolation_change':delta,'mesh_ratios':ratios,'meshes':[3000,6000,12000]}
            require(row['mesh_relative_change']<1e-6,'tilted ratio mesh convergence')
            rows.append(row)
        fits={}
        for count in [4,5]:
            tail=rows[-count:];x=[math.sqrt(r['D']) for r in tail];y=[r['coefficient_richardson'] for r in tail]
            for degree in [2,3]:
                fits[f'last{count}_degree{degree}']=float(np.polyfit(x,y,degree)[-1])
        predicted=rows[0]['predicted_coefficient']
        agreement=abs(fits['last5_degree2']-fits['last5_degree3'])
        require(agreement<1e-5,'tilted fit degree sensitivity')
        require(max(abs(v-predicted) for v in fits.values())<1e-5,'tilted fit/window agreement with analytic coefficient')
        result.append(dict(epsilon=epsilon,rows=rows,fit_intercept=fits['last5_degree2'],predicted=predicted,
                           fits=fits,fit_degree_difference=agreement,fit_points=5))
    return result

def main():
    flat=sturm_eigenvalue(.1,0.,3000,flat=True)
    require(abs(flat/(.1*(3*math.pi/4)**2)-1)<1e-6,'analytic flat-potential second eigenvalue')
    # Constant nonzero drift exercises both U and the Robin boundary analytically.
    slope=-.2;lo=3*math.pi/4;hi=math.pi
    f=lambda k:k*math.cos(2*k)-slope/(2*.1)*math.sin(2*k)
    for _ in range(60):
        mid=(lo+hi)/2
        if f(mid)*f(lo)>0:lo=mid
        else:hi=mid
    exact_robin=.1*((lo+hi)/2)**2+slope*slope/(4*.1)
    robin_values=[sturm_eigenvalue(.1,0.,n,slope=slope) for n in [1500,3000,6000]]
    computed_robin=robin_values[-1]
    robin_order=abs((robin_values[0]-robin_values[1])/(robin_values[1]-robin_values[2]))
    require(3.5<robin_order<4.5,'Robin second-order convergence')
    robin_extrapolated=(4*robin_values[-1]-robin_values[-2])/3
    require(abs(robin_extrapolated/exact_robin-1)<1e-8,'Robin extrapolated error')
    require(abs(computed_robin/exact_robin-1)<1e-6,'analytic nonzero Robin test')
    rows=[];reference=json.loads(Path(__file__).with_name('jost-results.json').read_text())
    for D in [.1,.05,.025,.0125]:
      for b in [0.,1.]:
        grids=[green(D,b,n) for n in [1500,3000,6000]]
        extrap=(4*grids[2]['lambda']-grids[1]['lambda'])/3
        double=green(D,b,6000,dtype=np.float64)
        float_error=abs(double['lambda']/grids[-1]['lambda']-1)
        require(float_error<1e-10,'float64/longdouble Green disagreement')
        matrix_check=None
        if D>=.05:
            ev=[sturm_eigenvalue(D,b,n,index=1) for n in [3000,6000]]
            ext=(4*ev[1]-ev[0])/3
            matrix_check={'meshes':[3000,6000],'values':ev,'extrapolated':ext,
                'relative_error':abs(ext/extrap-1),'raw_relative_errors':[abs(z/extrap-1) for z in ev]}
            require(abs(ext/extrap-1)<1e-7,'quartic Sturm lambda1/Green disagreement')
            require(abs(ev[1]/extrap-1)<abs(ev[0]/extrap-1),'quartic matrix not converging')
        lam,res,m=root(D,b,extrap,6000)
        lam2,res2,m2=root(D,b,extrap,12000)
        err=abs(lam2/extrap-1)
        require(err<(1e-10 if D>=.025 else 1e-8),'extrapolated cross-method disagreement')
        require(abs(lam2/lam-1)<1e-8 and res2<1e-10,'shooting refinement/residual')
        require(grids[-1]['residual']<1e-11,'Green residual')
        require(abs(grids[-1]['lambda']/grids[-2]['lambda']-1)<1e-7,'Green mesh refinement')
        old=next(q['tau'] for q in reference['mfpt'] if q['D']==D and q['b']==b)
        require(abs(grids[-1]['mfpt']/old-1)<1e-7,'MFPT comparison')
        l2=[sturm_eigenvalue(D,b,n) for n in [1500,3000,6000,12000]]
        l2ext=[(4*l2[i+1]-l2[i])/3 for i in range(3)]
        l2order=abs((l2[0]-l2[1])/(l2[1]-l2[2]))
        require(3.5<l2order<4.5,'lambda2 second-order mesh trend')
        require(abs(l2ext[-1]/l2ext[-2]-1)<1e-8,'lambda2 extrapolation stability')
        require(abs(l2[-1]/l2[-2]-1)<5e-6,'second eigenvalue refinement')
        tau=(4*grids[2]['mfpt']-grids[1]['mfpt'])/3
        correction=(4*grids[2]['correction']-grids[1]['correction'])/3
        k=math.sqrt(2)/(math.pi*(1 if b==0 else 2))*math.exp(-.25/D)
        row=dict(sturm_lambda1_check=matrix_check,float64_comparison={'lambda_relative_difference':float_error,'correction_difference':double['correction']-grids[-1]['correction']},lambda2_mesh_relative_change=abs(l2[-1]/l2[-2]-1),lambda2_meshes=[1500,3000,6000,12000],lambda2_order_ratio=l2order,lambda2_extrapolations=l2ext,lambda2_extrapolation_relative_change=abs(l2ext[-1]/l2ext[-2]-1),nodeless_residual_ratio=m2/max(res2,np.finfo(float).tiny),D=D,b=b,lambda_green_extrapolated=extrap,lambda_shooting=lam2,
            lambda2=l2ext[-1],lambda2_mesh_values=l2,spectral_ratio=l2ext[-1]/extrap,
            mfpt_extrapolated=tau,lambda_tau=extrap*tau,correction=correction,
            correction_over_lambda=correction/extrap,lambda_over_kramers=extrap/k,
            extrapolated_method_relative_difference=err,shooting_refinement_relative_change=abs(lam2/lam-1),
            shooting_residual=res2,shooting_minimum_interior=m2,green_mesh_results=grids)
        rows.append(row);print(D,b,extrap,err,l2[1],flush=True)
    asym=[]
    for D in [.009,.0063,.0044,.003]:
      for b in [0.,1.]:
        g=[green(D,b,n) for n in [3000,6000,12000]]
        t=(4*g[2]['mfpt']-g[1]['mfpt'])/3
        kT=math.pi*(1 if b==0 else 2)/math.sqrt(2)*math.exp(.25/D)
        require(abs(g[2]['mfpt']/g[1]['mfpt']-1)<1e-7,'small-noise MFPT refinement')
        asym.append(dict(D=D,b=b,ratio=t/kT,coefficient=(t/kT-1)/D,mesh_relative_change=abs(g[2]['mfpt']/g[1]['mfpt']-1)))
    fits={}
    for b in [0.,1.]:
        z=[r for r in asym if r['b']==b];coef=np.polyfit([r['D'] for r in z],[r['coefficient'] for r in z],2)
        fits[str(b)]={'quadratic_intercept':float(coef[-1]),'expected':1.5}
        require(abs(coef[-1]-1.5)<.002,'Kramers correction coefficient')
    tilted=tilted_validation()
    symmetric=tilted_mfpt(.05,0.,6000)
    for b,key in [(0.,'scaled_top'),(1.,'scaled_beyond')]:
        old=next(q['scaled_tau'] for q in reference['mfpt'] if q['D']==.05 and q['b']==b)
        require(abs(symmetric[key]/old-1)<1e-7,'tilted quadrature symmetric limit')
    result=dict(tolerances={'lambda2_mesh_relative':5e-6,'sturm_lambda1_extrapolated_relative':1e-7,'float64_rate_relative':1e-10,'tilted_intercept_absolute':1e-5,'tilted_fit_degree_difference':1e-5,'tilted_coefficient_mesh':1e-7,'lambda2_extrapolation_relative':1e-8,'nodal_margin_over_residual_or_epsilon':100},nonzero_robin_test={'computed':computed_robin,'exact':exact_robin,'slope':slope,'meshes':[1500,3000,6000],'mesh_values':robin_values,'order_ratio':robin_order,'extrapolated':robin_extrapolated},tilted_symmetric_limit=symmetric,tilted_quartic=tilted,flat_lambda2_test={'computed':flat,'exact':.1*(3*math.pi/4)**2},versions={'python':sys.version.split()[0],'numpy':np.__version__,'green_arithmetic':str(np.finfo(np.longdouble)),'grid_construction':'endpoints, arange and step evaluated in requested dtype','longdouble_eps':float(np.finfo(np.longdouble).eps),'float64_eps':float(np.finfo(np.float64).eps),'optimization_level':sys.flags.optimize,'debug_checks_enabled':__debug__,'platform':platform.platform(),'machine':platform.machine()},rows=rows,small_noise=asym,coefficient_fits=fits,scope='First two escape eigenvalues; not full spectrum. Cross-method root bracket uses Green estimate.')
    Path(__file__).with_name('escape-spectrum-results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
