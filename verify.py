#!/usr/bin/env python3
"""Finite controls for the GL(3) x GL(2) subconvexity exponent calculations. Offline. Requires sympy, numpy and mpmath.

All exponents and integer checks are exact. Floating checks have explicit
tolerances. No numerical extrapolation or proof of an asymptotic is attempted.
"""
from fractions import Fraction as F
from itertools import product
from math import gcd, pi, sqrt
import numpy as np
import sympy as sp
import mpmath as mp

if not __debug__:
    raise SystemExit("Assertions must be enabled.")
mp.mp.dps = 62
rng = np.random.default_rng(1297)


def scales():
    # All expressions in the corner checks are affine in log_k of the parameters.
    limit = F(9, 7)
    assert max(F(39,28)-min(F(7,48),F(9,80)),
               F(37,28)-min(F(5,48),F(9,80))) == limit-F(3,560)
    assert 2*(1-4*F(7,64)) > 1
    for N, p, X in product([F(18,7), F(3)], [F(0),-F(1,12)], [-F(3,20),F(0)]):
        Q=N/2-F(5,14)
        P=Q+p
        D=N+X-P-Q
        L=2*N+3*X-3*Q
        M=2*P+2-N
        H=M-P
        U=D+2*P-L
        assert U==P+2*Q-N-2*X
        assert N-3*Q/2<=limit and 2+2*Q-N==limit
        assert 1+4*Q-3*N/2<=F(15,14)
        assert 2+3*Q-2*N<=-F(5,14) and N<=min(Q+2,1+2*Q,3*Q)
        assert F(79,140)<=D<=F(67,84)
        assert H>=F(5,84) and U>=F(5,42)
        assert (N+L)/3-P==D and (2+L-2*P-H)/3==D
        outer=N+2*X-2*Q
        assert outer-L-M/2-P+L/2 == X/2-P-(Q+M)/2
        assert X+P+L-Q==2*outer+P
        assert outer+H+U==2+2*P-N
        assert outer+(M+U-D)/2==1+2*P+X/2-(N+Q)/2<=F(17,14)
        assert P+(X+M-Q)/2+D/4 == 1+7*P/4+3*X/4-N/4-3*Q/4
        assert P+(X+P-Q)/2+D/4 == N/4+5*P/4+3*X/4-3*Q/4
        if p==0:
            R=M-2*H-U
            assert R==2*N+2*X-3*Q-2>=F(2,35)
            assert D-R==2+Q-N-X>=F(1,7)
            assert H>=F(1,7) and D<=F(5,7)
            J=F(19,100)*D
            assert D-R-J>=F(1,140) and J*F(101,100)<H
            if N==3 and X==0:
                assert (P,M,D,L,U,R)==tuple(F(i,7) for i in (8,9,5,18,3,4))
    r=600
    beta=F(1,10**9)
    B=13*10**9
    m=6*B
    degree=64*12*216+2*384+6*384
    assert degree<200000 and beta<1/F(3000*degree)
    assert (B-r+1)*beta>12
    assert r*(F(7,1000)-min(F(1,40),1-F(9,10)))==-F(54,5)<-8
    assert -F(18,5)+F(1,10)-2==-F(11,2)
    zeta=F(1,400*m)
    assert F(19,100)*F(9,5)<F(1,2)-zeta
    assert 1-F(19,100)*F(11,2)+(m-2)*zeta<-F(1,25)
    assert F(79,140)/(50*m)==F(79,7000*m)
    print("PASS rational scales, 8 corners, degree bound",degree,"moment order",m)
    print("     final block saving before subpower losses",F(79,7000*m))


def symbols():
    x,y,w,z,A,B,l,k,t=sp.symbols('x y w z A B l k t', positive=True)
    V=sp.Function("V")
    L=V(sp.log(y/x))-sp.log(x*y)
    arg=sp.log(y/x)
    assert sp.simplify(sp.hessian(L,(x,y)).det()*x*x*y*y-
        (1+2*V(w).diff(w,2)-V(w).diff(w)**2).subs(w,arg))==0
    # Rational Laurent representation of the curvature, w=3 log(t).
    derivative=lambda f: sp.factor(t*sp.diff(f,t)/3)
    for sign in (1,-1):
        S=(sign*(t-1/t))**sp.Rational(3,2)
        F2=derivative(derivative(S))
        v1=sp.factor(derivative(F2)/F2)
        det=sp.factor(1+2*derivative(v1)-v1**2)
        assert sp.limit(det*9*(t-1)**2,t,1)==sp.Rational(3,4)
        assert sp.simplify(det.subs(t,2 if sign>0 else sp.Rational(1,2))) != 0
    b=A*sp.exp(w/3)-B*sp.exp(-w/3)
    phi=3*b*z**sp.Rational(1,3)-l*z
    assert sp.simplify(sp.hessian(phi,(z,w)).det()+
        (2*b**2+(A*sp.exp(w/3)+B*sp.exp(-w/3))**2)/(9*z**sp.Rational(4,3)))==0
    for sign in (1,-1):
        crit=(A/l)**sp.Rational(3,2)
        ph=sign*(3*A*z**sp.Rational(1,3)-l*z)
        assert sp.simplify(ph.diff(z).subs(z,crit))==0
        assert sp.simplify(ph.subs(z,crit)-sign*2*A**sp.Rational(3,2)/sp.sqrt(l))==0
    v=(A/B)**sp.Rational(3,2)
    f=3*A*z**sp.Rational(1,3)-B*z
    assert sp.simplify(f.diff(z).subs(z,v))==0
    assert sp.simplify(f.subs(z,v)-2*A*sp.sqrt(A/B))==0
    f2=B*z*x+2*A*sp.sqrt(A/(B*z))
    v2=A/B*x**(-sp.Rational(2,3))
    assert sp.simplify(f2.diff(z).subs(z,v2))==0
    assert sp.simplify(f2.subs(z,v2)-3*A*x**sp.Rational(1,3))==0
    logterm=sp.log(2*sp.pi*B**3*(k*k-z*z)/(A*z**3))
    g=z*logterm+z+k*sp.log((k+z)/(k-z))
    assert sp.simplify(g.diff(z)-logterm)==0
    assert sp.simplify(g.diff(z,2)+3/z+2*z/(k*k-z*z))==0
    for h in ('1e-6','0.02','0.2','0.7'):
        h=mp.mpf(h)
        zz=mp.findroot(lambda u:u**3-h**3*(1-u**2),h)
        assert 0<zz<1 and abs(zz**3-h**3*(1-zz**2))<mp.mpf('1e-50')
        if h<mp.mpf('0.1'):
            assert abs(zz+2*mp.atanh(zz)-3*h+h**3/3)<h**5
    for t0 in [0,mp.mpf('2.1'),-4,12]:
        kk=mp.mpf('10.2')
        def gamma_ratio(b):
            return mp.fprod(mp.gamma(b+1j*(t0+s*kk)/2)/mp.gamma(b-1j*(t0+s*kk)/2) for s in (1,-1))
        v=mp.cosh(mp.pi*kk)
        u=1j*mp.sinh(mp.pi*t0)
        assert abs(gamma_ratio(.75)/gamma_ratio(.25)-(v+u)/(v-u))<mp.mpf('1e-50')
    print("PASS symbolic Hessians, both signs, stationary values, gamma reflection and root")


def arithmetic():
    # Orthogonality test for regrouping the complete character sum.
    checked=0
    for q in range(1,17):
        assert sorted(r*pow(a,-1,q//r)%q for r in range(1,q+1) if q%r==0
                      for a in range(q//r) if gcd(a,q//r)==1)==list(range(q))
        roots=np.exp(2j*pi*np.arange(q)/q)
        for n in range(1,q+1):
            if q%n: continue
            V=q//n
            for sig,tau in product((-1,1),repeat=2):
                coeff=[sum(roots[(n*(-b*v+sig*3*pow(v,-1,V)))%q]
                        for v in range(V) if gcd(v,V)==1) for b in range(q)]
                for m in range(1,q+1):
                    lhs=sum(coeff[b]*roots[(-tau*b*m)%q] for b in range(q))
                    rhs=0 if gcd(m,q)!=n else q*roots[(-sig*tau*3*pow(m//n,-1,V)*n)%q]
                    assert abs(lhs-rhs)<1e-10
                    checked+=1
    units=[(s,v,pow(s,-1,v)) for v in range(1,13)
           for s in range(5*v,5*v+13) if gcd(s,v)==1]
    hits=zero=0
    for (s,v,i),(t,w,j) in product(units,repeat=2):
        for h in range(-9,10):
            cond=(h+w*i-v*j)%(v*w)==0
            if h==0:
                assert cond==(v==w and (s-t)%v==0)
                zero+=int(cond)
                continue
            a,r=divmod(h*s+w,v)
            b,q=divmod(h*t-v,w)
            c,e=divmod(a*b+1,h)
            assert cond==(r==q==e==0)
            if cond:
                hits+=1
                assert h*c-a*b==1 and (-b*s+c*v,-h*s+a*v)==(t,w)
                assert gcd(v,h)==gcd(v,w)==gcd(w,h)
                if c:
                    assert b*s+t==c*v and a*t-s==c*w and gcd(b,c)==1
                    assert F(w,s)==(a*F(t,s)-1)/c and F(v,t)==(b*F(s,t)+1)/c
    # Test Mobius removal also on nonprimitive columns.
    for a,b,c,h in [(2,3,7,1),(-2,-3,-7,-1),(5,7,12,3)]:
        for s,v in product(range(1,30),repeat=2):
            t=-b*s+c*v
            assert gcd(t,-h*s+a*v)==gcd(s,v)
            assert sum(sp.mobius(d) for d in sp.divisors(gcd(s,t)) if v%d==0)==int(gcd(s,v)==1)
    print("PASS character sums",checked,"nonzero matches",hits,"zero matches",zero,"and Mobius")


def paths():
    """Implicit Hessians in step space from the inverse map, both branches."""
    x,y=sp.symbols('x y',positive=True)
    for sign in (1,-1):
        h=(y/x)**sp.Rational(1,3)
        phi=(sign*(h-1/h))**sp.Rational(3,2)
        sx,sy=sp.diff(phi,x),sp.diff(phi,y)
        kernel=sp.diff(sx,y)
        ell=sp.log(-kernel)
        jfun=sp.lambdify((x,y),[kernel]+[sp.diff(ell,v,w) for v,w in
                            [(x,x),(x,y),(y,y)]],"mpmath", cse=True)
        funcs=[sp.lambdify((x,y),[f,sp.diff(f,x),sp.diff(f,y),
                     sp.diff(f,x,2),sp.diff(f,x,y),sp.diff(f,y,2)],"mpmath",cse=True)
               for f in (sy,sx)]
        one=mp.mpf(1)
        def evaluate(start,steps):
            n=len(steps)
            P=mp.matrix(n,1)
            J=mp.matrix(n)
            hs=[mp.matrix(n) for _ in steps]
            z=list(start)
            idx=[None,None]
            for i,w in enumerate(steps):
                a=i%2
                for sgn in (-1,1):
                    if sgn>0:
                        z[a]=w
                        idx[a]=i
                    p,dx,dy,dxx,dxy,dyy=funcs[a](*z)
                    P[i]+=sgn*p
                    for b,ib in enumerate(idx):
                        if ib is None: continue
                        J[i,ib]+=sgn*(dx,dy)[b]
                        for c,ic in enumerate(idx):
                            if ic is None: continue
                            hs[i][ib,ic]+=sgn*(dxx,dxy,dyy)[b+c]
                assert abs(J[i,i]-jfun(*z)[0])<mp.mpf('1e-52')
            E=(J**-1)[n-2:n,:]
            cols=list(range(0,n,3))
            curv=mp.matrix(2,len(cols))
            for k,c in enumerate(cols):
                assert mp.norm(E*J[:,c])<mp.mpf('1e-50')
                vec=-E*mp.matrix([a[c,c] for a in hs])
                curv[:,k]=vec
                for d in cols:
                    if c!=d:
                        assert mp.norm(E*mp.matrix([a[c,d] for a in hs]))<mp.mpf('1e-50')
            return P,J,curv
        start=(one,one*2) if sign==1 else (one*2,one)
        a,b=start
        K,lxx,lxy,lyy=jfun(a,b)
        expected=lxy*lxy-lxx*lyy
        assert abs(expected)>mp.mpf('.001') and K<0
        errors=[]
        for s in (mp.mpf('.001'),mp.mpf('1e-8'),mp.mpf('1e-16')):
            P,J,C=evaluate(start,[a,b+s,a,b+s,a+2*s,b+s])
            ratio=mp.det(C)/(2*s*s)
            errors.append(abs(ratio-expected))
        assert errors[2]<errors[1]<errors[0] and errors[2]<mp.mpf('1e-12')
        # Asymmetric two-block example and an independent inverse solve.
        steps=[start[i%2]+mp.mpf(j)/1000 for i,j in enumerate(
                        [1,9,-4,3,8,4,-5,8,9,4,16,-3])]
        P,J,C=evaluate(start,steps)
        assert min(abs(mp.det(C[:,i:i+2])) for i in (0,2))>mp.mpf('1e-9')
        def follow(pp):
            z=list(start)
            for i,w in enumerate(pp):
                a=i%2
                f=funcs[a]
                target=f(*z)[0]+w
                z[a]=mp.findroot(lambda v:(f(v,z[1]) if a==0 else f(z[0],v))[0]-target,
                                 z[a],solver='newton')
            return mp.matrix(z)
        eps=mp.mpf('1e-12')
        assert mp.norm(follow(P)-mp.matrix(steps[-2:]))<mp.mpf('1e-45')
        v=J[:,0]
        second=(follow(P+eps*v)+follow(P-eps*v)-2*follow(P))/eps**2
        assert mp.norm(second-C[:,0])<mp.mpf('1e-19')
        print("PASS 12-step inverse derivatives, sign",sign,
              "small displacement determinant error",mp.nstr(errors[-1],5))


def matrices():
    for J in (2,3,4):
        R,D=J**4,J**5
        i=np.arange(R)
        T=np.exp(2j*pi*((i[:,None]*i[None,:])%(J**3))/(J**3))/sqrt(D)
        assert abs(np.linalg.norm(T,2)-1)<1e-11
    # Six-factor direct cyclic expansion with unequal index sets.
    T=rng.normal(size=(3,4))+1j*rng.normal(size=(3,4))
    exact=np.trace(np.linalg.matrix_power(T@T.conj().T,3))
    cycle=0j
    for xs in product(range(3),repeat=3):
        for ys in product(range(4),repeat=3):
            z=1
            for i in range(3):
                z*=T[xs[i],ys[i]]*np.conj(T[xs[(i+1)%3],ys[i]])
            cycle+=z
    assert abs(cycle-exact)<1e-10*abs(exact) and np.linalg.norm(T,2)**6<=exact.real+1e-8
    # Both translation constraints, and what fails when the frequency range grows.
    d,b,t0=101,10,7
    for u,v in product(range(-12,13),repeat=2):
        mean=np.mean(np.exp((2j*pi/d)*((np.arange(d)*(u-b*v)*t0)%d)))
        assert abs(mean-int((u-b*v)%d==0))<1e-12
        if max(abs(u),abs(v))<=9:
            assert ((u-b*v)%d==0)==(u==v==0)
    assert (10-b*1)%d==0 and (1-b*(-10))%d==0
    # Finite 2D torus Poisson summation (DFT of a matrix sampled on all fine shifts).
    R,d,b,t0=3,29,5,2
    n=R*d
    f=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    traces=[]
    for a,c in product(range(d),repeat=2):
        u=f[a::d,c::d]
        tr=np.trace(np.linalg.matrix_power(u@u.conj().T,2)).real
        traces.append(tr)
    traces=np.reshape(traces,(d,d))
    coeff=np.fft.fft2(traces)/d**2
    part=sum(coeff[u,v] for u,v in product(range(d),repeat=2) if (u-b*v)%d==0)
    direct=np.mean([traces[t0*r%d,-t0*b*r%d] for r in range(d)])
    assert abs(part-direct)<1e-10
    # Actual submatrix inclusion and coefficient transfer with concentrated test vectors.
    d,b,t0=19,7,3
    rr=8
    w=rng.normal(size=(d,rr))+1j*rng.normal(size=(d,rr))
    w[0,0]=100
    weights=np.sum(abs(w)**2,axis=1)
    norms=[]
    bil=0
    for r in range(d):
        i=np.arange(t0*rr)
        x=1+(i+t0*r/d)/(100*t0)
        y=2+(i+t0*((-b*r)%d)/d)/(100*t0)
        h=(y[None,:]/x[:,None])**(1/3)
        t=np.exp(2j*pi*1000*(h-1/h)**1.5)/sqrt(1000)
        t_orig=t[::t0,::t0]
        norms.append(np.linalg.norm(t_orig,2))
        assert norms[-1]<=np.linalg.norm(t,2)+1e-12
        bil+=abs(w[r]@t_orig@w[-b*r%d].conj())
    assert bil<=np.linalg.norm(norms)*np.linalg.norm(weights)+1e-10
    assert weights@weights<=rr*np.sum(abs(w)**4)
    print("PASS resonant control, cyclic trace, paired DFT, short dual relations, grid and weights")


def han_phase():
    # Evaluate exact phase and its critical value at a family of admissible triples.
    pos=mp.mpf
    for sign in (1,-1):
        errors=[]
        for H in (8,16,32,64):
            k=pos(H)**7
            P=pos(H)**8
            M=pos(H)**9
            L=pos(H)**18
            D=pos(H)**5
            h=sign*(H**3//8)
            a,b=H*h+1,H*h-1
            c=H*H*h
            assert h*c-a*b==1
            ratio=pos(2)**sign
            l=h*L/P**2/D
            A=(2*mp.pi*k*k*L*a/(P**2*c))**(pos(1)/3)/(2*mp.pi*D)
            B=(2*mp.pi*k*k*L*b/(P**2*c))**(pos(1)/3)/(2*mp.pi*D)
            g=A*ratio**(pos(1)/3)-B/ratio**(pos(1)/3)
            assert l*g>0
            z0=(g/l)**pos('1.5')
            def f(v):
                z=mp.findroot(lambda t:t-v*mp.root(1-t*t,3),v)
                return z+2*mp.atanh(z)
            def actual(z):
                w=2*mp.pi*k*k*L*z/(P**2*c)
                return k*(f(mp.root(w*(a*ratio-1),3)/k)-
                          f(mp.root(w*(b/ratio+1),3)/k))/(2*mp.pi*D)-l*z
            zstar=mp.findroot(lambda t:mp.diff(actual,t), z0,solver='newton')
            assert zstar>0 and abs(mp.diff(actual,zstar))<mp.mpf('1e-45')
            assert l*mp.diff(actual,zstar,2)<0
            err=abs(actual(zstar)-sign*2*abs(g)**pos('1.5')/mp.sqrt(abs(l)))
            errors.append(err)
            assert err<100*(1/abs(H*h)+(D/k)**2)
        assert all(v<u/8 for u,v in zip(errors,errors[1:]))
        print("PASS exact Han critical phase, sign",sign,
              "errors",", ".join(mp.nstr(e,4) for e in errors))


def algebraic_control():
    # Exact checks of both algebraic branches in §2.2. A single rational
    # specialization with all conjugates nonzero modulo a prime also witnesses
    # the nonvanishing of the norm polynomial in characteristic zero.
    t=sp.Symbol("t")
    prime=10007
    assert sp.isprime(prime)
    def inv(x):
        return pow(int(x),-1,prime)
    def lin_solve(matrix,rhs):
        sol=[]
        for i,row in enumerate(matrix):
            val=rhs[i]-sum(row[h]*sol[h] for h in range(i))
            sol.append(val*inv(row[i])%prime)
        return sol
    roots={u*u%prime:u for u in range(1,prime)}
    for branch in (1,-1):
        g=branch*(t-1/t)
        # partial_x^a partial_y^b S = x^-a y^-b sqrt(g) P_ab(t)
        P={(0,0):g}
        for n in range(3):
            for a in range(n+1):
                b=n-a
                p=P[a,b]
                diff=t*(p.diff(t)+p*g.diff(t)/(2*g))/3
                for key,f in [((a+1,b),-a*p-diff),((a,b+1),-b*p+diff)]:
                    if key in P:
                        assert sp.cancel(P[key]-f)==0
                    P[key]=sp.cancel(f)
        for f in P.values():
            poly=sp.Poly(sp.cancel(f*t*(t*t-1)**2),t)
            assert poly.degree()<=6
        def evaluate(f,ti):
            u,v=sp.fraction(f)
            return int(u.subs(t,ti))*inv(v.subs(t,ti))%prime
        ts=[]
        for m in range(2,200):
            u=(m if branch==1 else inv(m))
            val=branch*(u-inv(u))%prime
            if val in roots:
                ts.append(u)
            if len(ts)==6: break
        assert len(ts)==6
        pos=[1,1]
        label=[-1,-1]
        data=[]
        for i,ti in enumerate(ts):
            j=i%2
            label[j]=i
            pos[j]=pos[1-j]*pow(ti,3 if j==1 else -3,prime)%prime
            root=roots[branch*(ti-inv(ti))%prime]
            jets={(a,b):root*evaluate(f,ti)*pow(pos[0],-a,prime)*pow(pos[1],-b,prime)%prime
                  for (a,b),f in P.items()}
            data.append((label.copy(),jets))
        value=1
        for signs in product((-1,1),repeat=6):
            deriv=[[0]*6 for _ in range(6)]
            cols=[[0]*6 for _ in range(2)]
            for i in range(6):
                a,b=i%2,1-i%2
                for h,sg in [(i,1),(i-1,-1)]:
                    if h<0: continue
                    ids,jet=data[h]
                    for k,c in enumerate(ids):
                        if c<0: continue
                        dx,dy=1-k,k
                        deriv[i][c]+=sg*signs[h]*jet[a+dx,b+dy]
                        if c in (0,3):
                            cols[c//3][i]+=sg*signs[h]*jet[a+2*dx,b+2*dy]
                assert all(v==0 for v in deriv[i][i+1:])
            s0,s1=[lin_solve(deriv,col) for col in cols]
            determinant=(s0[4]*s1[5]-s0[5]*s1[4])%prime
            assert determinant!=0
            value=value*determinant%prime
        assert value!=0
        print("PASS 64 radical conjugates, branch",branch,"ratios mod",prime,ts,
              "product of determinants",value)


def delta_controls():
    # The divisor-pair cancellation behind the scaled delta identity.
    def omega(x):
        return (x-F(1,2))*(1-x) if F(1,2)<x<1 else F(0)
    for T in (F(1,2),F(1),F(5,2),F(7),F(29,2)):
        for b in range(-32,33):
            if 2*abs(b)>=T*T: continue
            total=F(0)
            for q in range(1,int(T)+1):
                ram=sum(int(d*sp.mobius(q//d)) for d in sp.divisors(gcd(q,b)))
                for j in range(1,int(T/q)+2):
                    v=q*j
                    total+=ram*(omega(v/T)-omega(abs(b)/(v*T)))/(T*v)
            assert total==int(b==0)*sum(omega(j/T) for j in range(1,int(T)+1))/T
    # Check the Fourier mean-square majorant and a single occupied residue.
    for D in (1,5,24):
        for i in range(1,8):
            for step in (1,2,9):
                ms=np.arange(i,60,step)
                G=np.exp(-D*np.abs(np.log(ms[:,None]/ms[None,:])))
                assert np.max(G.sum(axis=1))<=1+2*60/(D*step)
                assert np.linalg.eigvalsh(G).min()>-1e-10
                assert G[0,0]==1
    print("PASS divisor-pair delta identity, progression Gram bounds and singleton control")



def main():
    scales()
    symbols()
    arithmetic()
    algebraic_control()
    delta_controls()
    paths()
    matrices()
    han_phase()
    print("All finite controls passed. Analytic estimates require the written argument.")


if __name__ == "__main__":
    main()

