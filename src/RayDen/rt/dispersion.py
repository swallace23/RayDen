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
    dens_args, B_args, coll_args = args
    X_var = X(r,w,dens_func,dens_args)
    Y_var = Y(r,w,B_func,B_args)
    U_var = U(r,w,coll_func,coll_args)
    return (jnp.sqrt((1/4)*(jnp.dot(Y_var,Y_var)-jnp.dot(k,Y_var)**2
            /jnp.dot(k,k))**2+(U_var-X_var)**2
            *(jnp.dot(k,Y_var)**2/jnp.dot(k,k))))

def Q(r,k,w,funcs,args):
    dens_func, B_func, coll_func = funcs
    dens_args, B_args, coll_args = args
    X_var = X(r,w,dens_func,dens_args)
    Y_var = Y(r,w,B_func,B_args)
    U_var = U(r,w,coll_func,coll_args)
    return (U_var*(U_var-X_var)-(1/2)*(jnp.dot(Y_var,Y_var)
            -jnp.dot(k,Y_var)**2/jnp.dot(k,k))+SR(r,k,w,funcs,args))


def n2(r,k,w,funcs,args):
    dens_func, _, coll_func = funcs
    dens_args, _, coll_args = args
    X_var = X(r,w,dens_func,dens_args)
    U_var = U(r,w,coll_func,coll_args)
    Q_var = Q(r,k,w,funcs,args)
    return 1-(X_var*(U_var-X_var))/Q_var

def AHH(r,k,w,funcs,args):
    return jnp.real(c**2/w**2*(jnp.linalg.norm(k,2)**2)-n2(r,k,w,funcs,args))

