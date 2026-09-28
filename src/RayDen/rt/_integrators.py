from functools import partial
from jax import grad, jit
from diffrax import diffeqsolve, ODETerm, SaveAt, Tsit5, Event, ForwardMode, DirectAdjoint
import jax.numpy as jnp
from ..constants import c, eps0, me, e
@partial(

    jit,

    static_argnames=(

        "funcs", "H_func", "use_event", "dim", "N_steps",

        "save_trajectory",

    ),

)

def _AHWFWC_tracer_jit(

        func_args,

        f,

        h0,

        theta_deg,

        phi_deg,

        T,

        N_steps,

        *,

        funcs,

        H_func,

        use_event,

        dim,

        save_trajectory=True,

    ):

    w = 2*jnp.pi*f

    k0_mag = w/c

    theta = jnp.deg2rad(theta_deg)

    phi = jnp.deg2rad(phi_deg)

    dHdr = grad(H_func,0)

    dHdk = grad(H_func,1)

    dHdw = grad(H_func,2)

    def vector_field(t,y,args):

        r,k = y

        w, funcs, func_args = args

        drdt = -dHdk(r,k,w,funcs,func_args)/dHdw(r,k,w,funcs,func_args)

        dkdt = dHdr(r,k,w,funcs,func_args)/dHdw(r,k,w,funcs,func_args)

        return drdt,dkdt

    def hit_ground(t,y,args,**kwargs):

        r,k = y

        z=r[-1]

        return z

    event = Event(hit_ground)

    term = ODETerm(vector_field)

    solver = Tsit5()

    t0=0.0

    t1=T

    if dim==3:

        r0 = jnp.array([0.0,0.0,h0])

        k0 = jnp.array([

            k0_mag * jnp.cos(theta) * jnp.cos(phi),

            k0_mag * jnp.cos(theta) * jnp.sin(phi),

            k0_mag * jnp.sin(theta)

        ])

    elif dim==2:

         r0 = jnp.array([0.0,h0])

         k0 = jnp.array([k0_mag*jnp.cos(theta),k0_mag*jnp.sin(theta)])

    elif dim==1:

         r0 = jnp.array([h0])

         k0 = jnp.array([k0_mag])

    else:

         raise ValueError("dim must be 1,2, or 3")

    y0=(r0,k0)

    saveat = (

        SaveAt(ts=jnp.linspace(t0, t1, N_steps))

        if save_trajectory

        else SaveAt(t1=True)

    )

    dt0=T/N_steps

    if use_event:

        sol = diffeqsolve(term,solver,t0=t0,t1=t1,dt0=dt0,y0=y0,

                      max_steps=100000, saveat=saveat,

                      args=(w,funcs,func_args),event=event,adjoint=ForwardMode())

    else:

        sol = diffeqsolve(term,solver,t0=t0,t1=t1,dt0=dt0,y0=y0,

                      max_steps=100000, saveat=saveat,

                      args=(w,funcs,func_args),adjoint=ForwardMode())

    return sol

@partial(jit, static_argnames=("dens_func", "N_steps", "use_event","dim"))
def _AHNFNC_tracer_jit(
    dens_args,
    f,
    h0,
    theta_deg,
    phi_deg,
    T,
    N_steps,
    *,
    dens_func,
    use_event,
    dim
):
    w = 2 * jnp.pi * f
    k0_mag = w / c
    theta = jnp.deg2rad(theta_deg)
    phi = jnp.deg2rad(phi_deg)

    dNdr = grad(dens_func, 0)

    def vector_field(t, y, args):
        r, k = y
        dens_args = args

        drdt = c**2 / w * k
        grad_N = dNdr(r, dens_args)
        dkdt = -e**2 / (2 * eps0 * me * w) * grad_N

        return drdt, dkdt

    def hit_ground(t, y, args, **kwargs):
        r, k = y
        return r[-1]

    term = ODETerm(vector_field)
    solver = Tsit5()

    t0 = 0.0
    t1 = T
    dt0 = T / N_steps

    if dim==3:
        r0 = jnp.array([0.0,0.0,h0])
        k0 = jnp.array([
            k0_mag * jnp.cos(theta) * jnp.cos(phi),
            k0_mag * jnp.cos(theta) * jnp.sin(phi),
            k0_mag * jnp.sin(theta)
        ])
    elif dim==2:
         r0 = jnp.array([0.0,h0])
         k0 = jnp.array([k0_mag*jnp.cos(theta),k0_mag*jnp.sin(theta)])
    elif dim==1:
         r0 = jnp.array([h0])
         k0 = jnp.array([k0_mag])
    else:
         raise ValueError("dim must be 1,2, or 3")

    y0 = (r0, k0)
    ts = jnp.linspace(t0, t1, N_steps)

    if use_event:
        # event = Event(hit_ground, root_finder=optx.Bisection(rtol=1e-6,atol=1e-9),direction=False)
        #ts = jnp.linspace(0.0,T,N_steps)
        sol = diffeqsolve(
            term,
            solver,
            t0=t0,
            t1=t1,
            dt0=T/1000,
            y0=y0,
            max_steps=2048,
            saveat=SaveAt(steps=True),
            args=dens_args,
            # event=event,
            adjoint=DirectAdjoint()
        )
    else:
        sol = diffeqsolve(
            term,
            solver,
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            max_steps=100000,
            saveat=SaveAt(ts=ts),
            args=dens_args,
            adjoint=ForwardMode()
        )

    return sol

