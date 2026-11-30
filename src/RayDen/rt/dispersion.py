from ..constants import e, me, eps0, c
import jax.numpy as jnp
# -------------- Hamiltonian Functions --------------------
def X(r,w,dens_func,dens_args):
    Ne = dens_func(r,dens_args)
    return Ne * e**2 / (me * eps0 * w**2)
def gyr(r,B_func, B_args):
       return e*B_func(r,B_args)/me
def Y(r,w,B_func,B_args):
       return gyr(r,B_func,B_args)/w
def Z(r,w,coll_func,coll_args):
       return coll_func(r,coll_args)/w
def U(r,w,coll_func,coll_args):
       return 1+Z(r,w,coll_func,coll_args)*1j


def SR(r,k,w,funcs,args):
    dens_func, B_func, coll_func = funcs
    dens_args, B_args, coll_args, mode = args
    X_var = X(r,w,dens_func,dens_args)
    Y_var = Y(r,w,B_func,B_args)
    U_var = U(r,w,coll_func,coll_args)
    if mode == "O":
       return (jnp.sqrt((1/4)*(jnp.dot(Y_var,Y_var)-jnp.dot(k,Y_var)**2
              /jnp.dot(k,k))**2+(U_var-X_var)**2
              *(jnp.dot(k,Y_var)**2/jnp.dot(k,k))))
    elif mode == "X":
       return -(jnp.sqrt((1/4)*(jnp.dot(Y_var,Y_var)-jnp.dot(k,Y_var)**2
              /jnp.dot(k,k))**2+(U_var-X_var)**2
              *(jnp.dot(k,Y_var)**2/jnp.dot(k,k))))


def Q(r,k,w,funcs,args):
    dens_func, B_func, coll_func = funcs
    dens_args, B_args, coll_args, _ = args
    X_var = X(r,w,dens_func,dens_args)
    Y_var = Y(r,w,B_func,B_args)
    U_var = U(r,w,coll_func,coll_args)
    return (U_var*(U_var-X_var)-(1/2)*(jnp.dot(Y_var,Y_var)
            -jnp.dot(k,Y_var)**2/jnp.dot(k,k))+SR(r,k,w,funcs,args))

# refractive index
def n2(r,k,w,funcs,args):
    dens_func, _, coll_func = funcs
    dens_args, _, coll_args, _ = args
    X_var = X(r,w,dens_func,dens_args)
    U_var = U(r,w,coll_func,coll_args)
    Q_var = Q(r,k,w,funcs,args)
    return 1-(X_var*(U_var-X_var))/Q_var

# Appleton-Hartree Hamiltonian
def AHH(r,k,w,funcs,args):
    return jnp.real(c**2/w**2*(jnp.linalg.norm(k,2)**2)-n2(r,k,w,funcs,args))

def polarization(r,k,w,funcs,args):
    dens_func, B_func, coll_func = funcs
    dens_args, B_args, coll_args, _ = args
    X_var = X(r,w,dens_func,dens_args)
    Y_var = Y(r,w,B_func,B_args)
    U_var = U(r,w,coll_func,coll_args)

    Y_parallel = jnp.dot(k, Y_var) / jnp.linalg.norm(k)
    Y_perp_sq = jnp.dot(Y_var, Y_var) - Y_parallel**2

    return 1j * (0.5 * Y_perp_sq + SR(r, k, w, funcs, args)) / (
        (U_var - X_var) * Y_parallel
    )

# critical point in Z for mode switching
def Zt(r,k,w,funcs,args):
     dens_func, B_func, coll_func = funcs
     dens_args, B_args, coll_args, _ = args
     Y_var = Y(r,w,B_func,B_args)
     k_norm = jnp.linalg.norm(k)
     Y_norm = jnp.linalg.norm(Y_var)
     cos_theta = jnp.dot(k, Y_var) / (k_norm * Y_norm)
     sin2_theta = 1.0 - cos_theta**2
     abs_cos_theta = jnp.abs(cos_theta)
     return Y_norm*sin2_theta/(2*abs_cos_theta)

# Booker quartic Hamiltonian (Fontell eq 4.27)
def BQH(r,k,w,funcs,args):
    dens_func, B_func, coll_func = funcs
    dens_args, B_args, coll_args, _ = args
    X_var = X(r,w,dens_func,dens_args)
    Y_var = Y(r,w,B_func,B_args)
    U_var = U(r,w,coll_func,coll_args)
    Y_norm = jnp.linalg.norm(Y_var)
    k_norm = jnp.linalg.norm(k)
    term1=(U_var**2*(U_var-X_var)-U_var*Y_norm**2)*float(c)**4*k_norm**4
    term2 = X_var*jnp.dot(k,Y_var)**2*float(c)**4*k_norm**2
    term3 = (Y_norm**2*(2*U_var-X_var)-2*U_var*(U_var-X_var)**2)*c**2*k_norm**2*w**2
    term4 = -X_var*jnp.dot(k,Y_var)**2*c**2*w**2
    term5 = (U_var-X_var)*((U_var-X_var)**2-Y_norm**2)*w**4
    return jnp.real(term1+term2+term3+term4+term5)

