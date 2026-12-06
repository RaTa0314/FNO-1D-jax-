import jax
import jax.numpy as jnp

#inp -> lifted -> gelu(spe_conv + node_conv) (depth times)  -> down_lifted -> outp
#spe_conv : rfft(only mode modes) -> h@W(einsum) -> irfft (notice n)
#node_conv : h@W(einsum) + b

def init_fno(key, modes, width, depth) :
    keys = jax.random.split(key, 5)
    keys_lu = keys[0]
    keys_sc_r = jax.random.split(keys[1], depth)
    keys_sc_i = jax.random.split(keys[2], depth)
    keys_nc = jax.random.split(keys[3], depth)
    keys_ld = keys[4]

    params = {}

    lu = {}
    lu["W"] = jax.random.normal(keys_lu, (1, width))
    lu["b"] = jnp.zeros(width)
    params["l_u"] = lu

    spectr_conv_layers = []
    node_conv_layers = []

    for k_r, k_i, k_nc in zip(keys_sc_r, keys_sc_i, keys_nc):
        sc_l = {}
        sc_l["W_re"] = jax.random.normal(k_r, (modes, width, width)) / (width * width)
        sc_l["W_im"] = jax.random.normal(k_i, (modes, width, width)) / (width * width)
        spectr_conv_layers.append(sc_l)
        nc_l = {}
        nc_l["W"] = jax.random.normal(k_nc, (width, width)) / jnp.sqrt(width)
        nc_l["b"] = jnp.zeros(width)
        node_conv_layers.append(nc_l)
    
    params["nc"] = node_conv_layers
    params["sc"] = spectr_conv_layers
    
    ld = {}
    ld["W"] = jax.random.normal(keys_ld, (width,)) / jnp.sqrt(width)
    ld["b"] = jnp.zeros((1,))
    params["l_d"] = ld

    return params


def fno_forward(params, u0) :
    
    #inp -> lifted -> gelu(spe_conv + node_conv) (depth times)  -> down_lifted -> outp
    #spe_conv : rfft(only mode modes) -> h@W(einsum) -> irfft (notice n)
    #node_conv : h@W(einsum) + b

    #u0.shape = (n,)

    #lifting up
    h = jnp.einsum("i, jk -> ki", u0, params["l_u"]["W"]) + params["l_u"]["b"][:, None]
    #u0(n,) W(1,w)

    def neural_step (u, sc, nc) :
        #spec_conv
        u_h = jnp.fft.rfft(u)[:, :sc["W_re"].shape[0]]
        u_hf = jnp.einsum("ij, jik -> kj", u_h, sc["W_re"]+sc["W_im"] * 1j) #u_h(w,m) W(m,w,w)
        u_sc = jnp.fft.irfft(u_hf, n = u.shape[-1])

        #node_conv
        u_nc = jnp.einsum("ij, ik -> kj", u, nc["W"]) +  nc["b"][:,None]
        #u(w,n), W(w,w), b(w)
        
        return u_sc + u_nc

    for sc, nc in zip(params["sc"][:-1], params["nc"][:-1]):
        h = neural_step(h, sc, nc)
        h = jax.nn.gelu(h)
    h = neural_step(h, params["sc"][-1], params["nc"][-1])

    output = jnp.einsum("ij, i -> j", h, params["l_d"]["W"]) + params["l_d"]["b"]
    #h(w,n) W(w)

    return output

def relative_l2(pred, true) :
    return jnp.sqrt( jnp.sum( (pred-true)**2 ) / jnp.sum( true**2 ) )
