from . import dispersion as AH
import jax.numpy as jnp
from jax import grad, jit, config, vmap
from diffrax import diffeqsolve, ODETerm, SaveAt, Tsit5, Event, ForwardMode, DirectAdjoint,RESULTS
from functools import partial
from ._integrators import _AHWFWC_tracer_jit, _AHNFNC_tracer_jit

# prevent float underflow at low altitude
config.update("jax_enable_x64", True)

def tracer(funcs, func_args,f,H_func=AH.AHH, h0=10.0,theta_deg=30.0,phi_deg=None,T=5.0e-3,
                 N_steps = 1000, use_event=True,dim=2, background="WFWC"):
    """A generalized ionospheric ray tracer implemented with JAX and diffrax.

    Parameters:
    funcs (tuple): three JAX functions with call signature func(r, args) which describe the model
    electron density, magnetic field, and collision frequency respectively.
    Function return values must be in SI units (m^{-3}, T, Hz).
    r must be a vector of dimension 1, 2, or 3 that denotes position in Cartesian coordinates
    (in meters). Altitude must be the last component.
    func_args (tuple): a tuple of three JAX arrays which are passed into the N, B, and nu functions
    respectively
    f (float): wave transmit frequency in Hz
    H_func (callable): Hamiltonian for ray tracing. Default is Appleton-Hartree.
    h0 (float): ray launch altitude in meters. Must be non-zero if use_event=True
    theta_deg (float): ray launch elevation angle in degrees.
    phi_deg (float): ray launch azimuthal angle in degrees.
    T (float): max evaluation time.
    t_eval (int): number of time steps to save to output.
    use_event (bool): If True, stop evaluation when ray hits z = 0.
    Ground reflection not currently supported.
    dim (int): dimension of solution space. Must be 1, 2, or 3.

    Returns:
    diffrax.Solution: see https://docs.kidger.site/diffrax/api/solution/#diffrax.Solution
    """
    if phi_deg is None and dim==3:
        raise ValueError("Must provide phi_deg (azimuthal launch angle) when dim=3")
    if background=="WFWC":
        if len(funcs)!=3:
            raise ValueError("Must provide density, field, and collision model for WFWC tracing")
        return _AHWFWC_tracer_jit(
             func_args, f, h0, theta_deg,phi_deg,T,N_steps,
            funcs=funcs,H_func=H_func,use_event=use_event,dim=dim,
        )
    elif background=="NFNC":
        dens_func = funcs[0]
        dens_args = func_args[0]
        return _AHNFNC_tracer_jit(dens_args,f,h0,theta_deg,phi_deg,T,N_steps,dens_func=dens_func,use_event=use_event,dim=dim)

def make_tracer(background,model, dim, N_steps,use_event):
    # arbitrarily chosen for warmup
    example_inits = {
        "f": 3.0e6,
        "h0": 10.0,
        "theta": 30.0,
        "phi": 30.0,
        "T": 5e-6
    }
    # defaults for dynamic arguments
    args = (model["dens_args"],model["mag_args"],model["coll_args"])
    def tracer_wfwc(model, f, h0,theta,phi,T):
        funcs = (model.get("dens_func"), model.get("mag_func"), model.get("coll_func"))
        func_args = (model.get("dens_args"), model.get("mag_args"), model.get("coll_args"))
        H_func = model.get("H")
        return _AHWFWC_tracer_jit(func_args=func_args, f=f,h0=h0,theta_deg=theta,
                                 phi_deg=phi,T=T, N_steps=N_steps,
                                 funcs=funcs, H_func = H_func, use_event=use_event, dim=dim)
    def tracer_nfnc(model, f, h0,theta,phi,T):
        dens_args = model["dens_args"]
        dens_func = model["dens_func"]
        return _AHNFNC_tracer_jit(dens_args=dens_args,f=f,h0=h0,theta_deg=theta,phi_deg=phi,T=T,N_steps=N_steps,
                                  dens_func=dens_func,use_event=use_event,dim=dim)
    if background=="WFWC":

        sol = tracer_wfwc(model=model,f=example_inits["f"],h0=example_inits["h0"],
                    theta=example_inits["theta"], phi=example_inits["phi"],
                    T=example_inits["T"])
        sol.ys[0].block_until_ready()
        return tracer_wfwc

    elif background=="NFNC":
        sol = tracer_nfnc(model=model,f=example_inits["f"],h0=example_inits["h0"],
                    theta=example_inits["theta"], phi=example_inits["phi"],
                    T=example_inits["T"])
        sol.ys[0].block_until_ready()
        return tracer_nfnc
    else:
        raise ValueError("Invalid background")

def make_model(dens_func, dens_args, mag_func=None, mag_args=None, coll_func=None,
                coll_args=None, hamiltonian=None):
    return {
        "dens_func": dens_func,
        "mag_func": mag_func,
        "coll_func": coll_func,
        "dens_args": dens_args,
        "mag_args": mag_args,
        "coll_args": coll_args,
        "H": hamiltonian
    }

def make_inits(f,h0,theta,phi,T):
    return {
        "f": f,
        "h0": h0,
        "theta": theta,
        "phi": phi,
        "T": T
    }


def make_wfwc_reflection_batch(model, dim=3, N_steps=1000):
    """Return a jitted, frequency-vectorized WFWC ground-return classifier.

    Unlike ``make_tracer``, this path saves only the terminal solver state.
    It is intended for calculations that need the event result but not the
    full ray trajectory.
    """
    funcs = (
        model.get("dens_func"),
        model.get("mag_func"),
        model.get("coll_func"),
    )
    H_func = model.get("H")

    def trace_one(func_args, frequency):
        sol = _AHWFWC_tracer_jit(
            func_args=func_args,
            f=frequency,
            h0=10.0,
            theta_deg=40.0,
            phi_deg=0.0,
            T=5e-3,
            N_steps=N_steps,
            funcs=funcs,
            H_func=H_func,
            use_event=True,
            dim=dim,
            save_trajectory=False,
        )
        return sol.result == RESULTS.event_occurred

    return jit(vmap(trace_one, in_axes=(None, 0)))

