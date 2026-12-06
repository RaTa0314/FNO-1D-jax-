import jax
import jax.numpy as jnp

def sample_initial_condition (key, n):
    #generate 2n random variable as amplitute fo every freq
    #625 / ((2 pi m)^2 + 25)^2
    key_i, key_r = jax.random.split(key, 2)
    ar = jax.random.normal(key_r, (n//2+1,))
    ai = jax.random.normal(key_i, (n//2+1,))
    m_var = jnp.arange(n//2+1)
    var = 625 / ((2*jnp.pi*m_var)**2 + 25)**2
    spectr = jnp.sqrt(var*2)*(ar+1j*ai)*n/2
    return jnp.fft.irfft(spectr.at[0].set(0), n = n)


def solve_burgers(u0, nu, t_final, dt):
    #u_t + u*u_x = nu u_xx
    #in feq_x space
    #u_k+1 = (u_k - dt * fft(u* ifft(w fft(u_x)))/(1+nu w^2 dt)
    #-> (u_h - dt * uux_h)/(1+nu w^2 dt)
    omega = 2 * jnp.pi * jnp.arange(u0.shape[-1]//2+1)
    def one_step(u,_):
        u_h = jnp.fft.rfft(u)
        u_x = jnp.fft.irfft(1j * omega * u_h, n = u.shape[-1])
        uux_h = jnp.fft.rfft(u*u_x)
        un_h = (u_h - uux_h * dt)/(1+nu * omega**2 * dt )
        return (jnp.fft.irfft(un_h, n = u.shape[-1]),_)

    uT, _ = jax.lax.scan(one_step, u0, None, length = round(t_final/dt))
    return uT

def make_dataset(key, num_samples, n, nu, t_final, dt) :
    keys = jax.random.split(key, num_samples)
    u0 = jax.vmap(sample_initial_condition, in_axes = (0, None))(keys, n)
    uT = jax.vmap(solve_burgers, in_axes = (0, None, None, None))( u0, nu, t_final, dt)
    return u0, uT