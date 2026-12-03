.. _sec-starved-2d:

Testing: a first look at the 2D PINN
====================================

.. warning::

   This chapter is a **test**, not a result. There is no 2D reference yet
   (no exact solution, no 2D finite difference solver), so we cannot say how
   accurate the PINN is. We only look at whether its solution makes physical
   sense.

The problem
-----------

We go from the line to the plane: the elliptical contact of
:eq:`eq-geometrie-2d`, with the conservative 2D equation
:eq:`eq-reynolds-theta-2d` and the same Fischer-Burmeister condition as in 1D.
We take :math:`D = 1` (a circular contact) and the same oil layer as in 1D.

The inlet brings an oil layer :math:`H_{\text{oil}}` of the **same thickness
for every** :math:`Z`. This is an assumption. So, on the inlet line,

.. math::

   \theta_{in}(Z) = 1 - \frac{H_{\text{oil}}}{H(X_{in}, Z)} .

On the two sides :math:`Z = \pm Z_{max}`, we impose :math:`P = 0`. We impose no
condition on :math:`\theta` there: the oil is only carried along :math:`X`, so
nothing comes in through the sides. The sides are far enough that the gap is
thicker than :math:`H_{\text{oil}}` there. So no pressure can build up near
them anyway.

The network
-----------

We use the same method as in 1D (:ref:`sec-pinn-starved`): two outputs,
:math:`P` and :math:`\theta`, and conditions built into the output.

- **Symmetry.** :math:`H` does not change when :math:`Z` becomes :math:`-Z`,
  so :math:`P` and :math:`\theta` should not change either. Instead of
  :math:`Z`, the network receives :math:`Z^2`. The symmetry then holds
  exactly, and the slope :math:`\partial P / \partial Z` is zero on the centre
  line.
- **Boundaries.** The 1D distance function is multiplied by a factor that is
  zero on the two sides :cite:p:`sukumar2021exact`:
  :math:`P = (1 + s_X)^2 (1 - s_X)(1 - s_Z^2) \cdot \mathrm{softplus}(N_P)^2`,
  with :math:`X` and :math:`Z` scaled to :math:`[-1, 1]`. The pressure is never
  negative. It is zero on the four sides, and its slope is zero at the inlet.

.. literalinclude:: /../src/pinn/reynolds_2d_starved.py
   :pyobject: PressureAndVoidFractionNetwork2D

A check without a reference
---------------------------

Even without a reference, one check is possible. No oil goes out through the
sides. So all the oil that enters at the inlet must cross every line
:math:`X = \text{const}`. Summed over :math:`Z`, the flow rate must be the
same everywhere:

.. math::

   Q(X) = \int_{-Z_{max}}^{Z_{max}}
   \left[ (1 - \theta) H - H^3 \frac{\partial P}{\partial X} \right] \mathrm{d}Z
   = 2 Z_{max} H_{\text{oil}} .

If :math:`Q` goes down along :math:`X`, the network loses oil.

A new way to cheat, and the fix
-------------------------------

With the loss copied from 1D, the network found a new way to cheat. It is
the same idea as the oil that left backwards in 1D, but now it goes sideways:

- The flow moved by pressure is :math:`H^3 \nabla P`. Far from the contact,
  :math:`H` is large, so a **tiny** pressure there moves **a lot** of oil.
- But in the Fischer-Burmeister function, a tiny pressure costs almost
  nothing. When :math:`P` is much smaller than :math:`\theta`, we get
  :math:`\varphi \approx P`, so the loss only grows like :math:`P^2`.
- So the network built a small pressure bump upstream of the contact, and
  pushed the oil sideways around it. In the contact itself it kept
  :math:`P \approx 0` and :math:`\theta \approx 0`: complementarity holds
  there, but there is no pressure.

A larger weight :math:`\lambda_{FB}` on the Fischer-Burmeister term made this
**worse**, not better: the network made the pressure even smaller everywhere.

The fix is to put :math:`H^3 P` in the Fischer-Burmeister function instead of
:math:`P`:

.. math::

   \varphi = H^3 P + \theta - \sqrt{(H^3 P)^2 + \theta^2} .

Since :math:`H > 0`, this is exactly the same condition: :math:`H^3 P \geq 0`,
:math:`\theta \geq 0` and :math:`H^3 P\, \theta = 0`. But now a small pressure
where :math:`H` is large costs about as much as the oil it can move.

.. literalinclude:: /../src/pinn/reynolds_2d_starved.py
   :pyobject: residuals

What we see
-----------

.. plot:: ../figures/starved_pinn_2d.py

The solution now has the right overall shape. The pressure peak sits near the
contact. In the middle of the contact :math:`\theta` is zero, so the film is
full, and :math:`\theta` rises on both sides. On the right map, the black line
surrounds this full-film zone. The bump far upstream is gone.

But it is not right yet, and we cannot trust the numbers:

- **Complementarity is still broken upstream.** The cut along the centre line
  shows a long pressure tail before the peak, where :math:`\theta` is still
  clearly positive. In the true solution, :math:`P` is exactly zero wherever
  :math:`\theta > 0`. The pressure is small there, but it is the same kind of
  cheat as before, only weaker.
- The flow rate :math:`Q` still goes down a little along :math:`X`: the
  network loses some oil (see the figure title).
- Compared with 1D, the pressure is lower and the pressure zone is smaller.
  This is what we expect, because in 2D part of the oil escapes sideways. But
  it is only a plausibility argument, not a check.
- Only one seed has been run.

To turn this test into a result, we need a reference. The simplest one is the
case :math:`D = 0`: each line :math:`Z = \text{const}` is then a 1D problem,
so the 1D analytical solution, rescaled line by line, gives an exact 2D
field. The real check for :math:`D > 0` needs a 2D finite difference solver.
