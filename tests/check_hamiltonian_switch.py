"""Hamiltonian switching checks. Run: python tests/check_hamiltonian_switch.py."""

from unittest.mock import patch
import jax
import jax.numpy as jnp
import numpy as np
from RayDen.rt import parameterization, make_wfwc_tracer
from RayDen.rt import _integrators as integrators
from RayDen.rt.dispersion import AHH, BQH, X
from RayDen.constants import c, e, me, eps0

def low(r, k, w, funcs, args): return r[0] + jnp.dot(k,k) + w
def high(r, k, w, funcs, args): return 2*r[0] + 3*jnp.dot(k,k) + 2*w
with (patch.object(integrators, 'AHH', low), patch.object(integrators, 'BQH', high),
      patch.object(integrators, 'X', lambda r, w, f, a: r[0]),
      patch.object(integrators, 'Y', lambda r, w, f, a: jnp.array([0., 0., r[1]]))):
    for x, field, transverse, bqh in (
        (.099, .2, 0., False), (.1, .2, 0., False), (.101, .2, 0., True),
        (.899, .2, 0., True), (.9, .2, 0., True), (.901, .2, 0., False),
        (1., .2, .01, True), (1., .2, 0., False), (.5, .0001, .01, False),
    ):
        r = jnp.array([x, field, 0.])
        k = jnp.array([transverse / c, 0., .1])
        selected = high if bqh else low
        fn = lambda r, k, w: integrators._wfwc_hamiltonian(r, k, w, (None,)*3, (None,None,None,'O'), low)
        np.testing.assert_equal(jax.jit(fn)(r,k,1.),selected(r,k,1.,None,None))
        for i in (0,1,2):
            np.testing.assert_allclose(jax.grad(fn,i)(r,k,1.),jax.grad(selected,i)(r,k,1.,None,None))
print('Hamiltonian selection and derivatives agree for parallel, oblique and weak-field cases.')

f=1e7; w=2*jnp.pi*f; critical=me*eps0*w*w/e**2
def constant(r,a): return a
def ah_only(r,k,w,funcs,args): return AHH(r,k,w,funcs,args)
for ratio in (.05,.2,.95):
    fields=tuple(parameterization(constant,jnp.asarray(a)) for a in (ratio*critical,jnp.array([1e-5,0.,3e-5]),100.))
    default=make_wfwc_tracer(*fields,N_steps=8,use_event=False)(f,T=1e-7)
    explicit=make_wfwc_tracer(*fields,N_steps=8,use_event=False,hamiltonian=BQH if ratio>.1 else ah_only)(f,T=1e-7)
    assert all(np.isfinite(x).all() for x in default.ys)
    for actual,expected in zip(default.ys,explicit.ys): np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
    print('Constant X',ratio,'matches selected Hamiltonian.')

def density(r,a): return critical*(.05+r[-1]*.0005)
fields=(parameterization(density,None),parameterization(constant,jnp.array([1e-5,0.,3e-5])),parameterization(constant,100.))
for sign,height in ((1.,10.),(-1.,200.)):
    sol=make_wfwc_tracer(*fields,N_steps=32,use_event=False)(f,T=1e-6,initial_position=jnp.array([10000.,0.,height]),initial_wavevector=jnp.array([.1,0.,sign*w/c]))
    assert all(np.isfinite(x).all() for x in sol.ys)
    xs=np.asarray([X(r,w,density,None) for r in sol.ys[0]])
    assert xs.min()<.1 and xs.max()>.1,xs
    print('Threshold crossed without stopping:',xs[0],xs[-1])
