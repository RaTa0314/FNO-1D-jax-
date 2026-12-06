import jax
import jax.numpy as jnp

#inp -> lift -> gelu(spe_conv + pointwise_conv) (depth times)  -> proj -> outp
#spe_conv : rfft(only mode modes) -> h@W(einsum) -> irfft (notice n)
#pointwise_conv : h@W(einsum) + b

def init_fno(key, modes, width, depth) :
    keys = jax.random.split(key, 5)
    keys_lift = keys[0]
    keys_sc_r = jax.random.split(keys[1], depth)
    keys_sc_i = jax.random.split(keys[2], depth)
    keys_pc = jax.random.split(keys[3], depth)
    keys_proj = keys[4]

    params = {}

    lift = {}
    lift["W"] = jax.random.normal(keys_lift, (1, width))
    lift["b"] = jnp.zeros(width)
    params["lift"] = lift

    spectr_conv_layers = []
    pointwise_conv_layers = []

    for k_r, k_i, k_pc in zip(keys_sc_r, keys_sc_i, keys_pc):
        sc_l = {}
        sc_l["W_re"] = jax.random.normal(k_r, (modes, width, width)) / (width * width)
        sc_l["W_im"] = jax.random.normal(k_i, (modes, width, width)) / (width * width)
        spectr_conv_layers.append(sc_l)
        pc_l = {}
        pc_l["W"] = jax.random.normal(k_pc, (width, width)) / jnp.sqrt(width)
        pc_l["b"] = jnp.zeros(width)
        pointwise_conv_layers.append(pc_l)
    
    params["pc"] = pointwise_conv_layers
    params["sc"] = spectr_conv_layers
    
    proj = {}
    proj["W"] = jax.random.normal(keys_proj, (width,)) / jnp.sqrt(width)
    proj["b"] = jnp.zeros((1,))
    params["proj"] = proj

    return params


def fno_forward(params, u0) :
    
    #inp -> lift -> gelu(spe_conv + pointwise_conv) (depth times)  -> proj -> outp
    #spe_conv : rfft(only mode modes) -> h@W(einsum) -> irfft (notice n)
    #pointwise_conv : h@W(einsum) + b

    #u0.shape = (n,)

    #lifting up
    h = jnp.einsum("i, jk -> ki", u0, params["lift"]["W"]) + params["lift"]["b"][:, None]
    #u0(n,) W(1,w)

    def fourier_layer (u, sc, pc) :
        #spec_conv
        u_h = jnp.fft.rfft(u)[:, :sc["W_re"].shape[0]]
        u_hf = jnp.einsum("ij, jik -> kj", u_h, sc["W_re"]+sc["W_im"] * 1j) #u_h(w,m) W(m,w,w)
        u_sc = jnp.fft.irfft(u_hf, n = u.shape[-1])

        #pointwise_conv
        u_pc = jnp.einsum("ij, ik -> kj", u, pc["W"]) +  pc["b"][:,None]
        #u(w,n), W(w,w), b(w)
        
        return u_sc + u_pc

    for sc, pc in zip(params["sc"][:-1], params["pc"][:-1]):
        h = fourier_layer(h, sc, pc)
        h = jax.nn.gelu(h)
    h = fourier_layer(h, params["sc"][-1], params["pc"][-1])

    output = jnp.einsum("ij, i -> j", h, params["proj"]["W"]) + params["proj"]["b"]
    #h(w,n) W(w)

    return output

def relative_l2(pred, true) :
    return jnp.sqrt( jnp.sum( (pred-true)**2 ) / jnp.sum( true**2 ) )
