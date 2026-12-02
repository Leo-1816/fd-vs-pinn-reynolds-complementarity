.. _sec-pinn-starved:

PINN: pressure and void fraction as two outputs
===============================================

The approach
------------

We follow :cite:t:`cheng2023hlnets` (section 2.3.3). The network has **two
outputs**, the pressure :math:`P` and the void fraction :math:`\theta`. The
loss contains the conservative Reynolds equation :eq:`eq-reynolds-theta` and
the Fischer-Burmeister function :eq:`eq-fischer-burmeister`:

.. math::

   \mathcal{L} = \frac{1}{N} \sum_i r(X_i)^2
   + \lambda_{FB} \frac{1}{N} \sum_i \varphi(X_i)^2
   + \lambda_{in} \left( \theta(X_{in}) - \theta_{in} \right)^2 .

Conditions built into the network
---------------------------------

Some conditions are not left to the loss: the network output is shaped so that
they always hold.

- :math:`P = (1 + s)^2 (1 - s) \cdot \mathrm{softplus}(N_P)^2`, where
  :math:`s` is :math:`X` scaled to :math:`[-1, 1]` (:math:`s = -1` at the inlet,
  :math:`s = 1` at the outlet).
  The pressure is never negative, it is zero at both ends, and its slope is
  zero at the inlet.
- :math:`\theta = \mathrm{sigmoid}(N_\theta)`, so :math:`0 \leq \theta \leq 1`.

.. literalinclude:: /../src/pinn/reynolds_1d_starved.py
   :pyobject: PressureAndVoidFractionNetwork

Multiplying the network output by a function that is zero on the boundary is
the "distance function" method of :cite:t:`sukumar2021exact`, also used by
:cite:t:`cheng2023hlnets`.

**Why a class here.** Until now, the networks were a plain chain of layers
(``nn.Sequential``). This one needs extra steps that a chain cannot do: scale
:math:`X` before the first layer, split the output in two, and multiply the
pressure by the distance function, which needs :math:`X` again at the end. In
PyTorch, the standard way to write such a custom network is a small class that
inherits from ``nn.Module``: the layers are created in ``__init__``, and
``forward`` says how :math:`X` becomes :math:`(P, \theta)`
:cite:p:`pytorch_module,pytorch_build_model_tutorial`. Calling ``network(X)``
then runs ``forward``, so the built-in conditions can never be forgotten.

What we learned on the way
--------------------------

Applied as published, the method did not work on our case. Each fix below
answers one way the network found to "cheat":

- **The oil left backwards through the inlet.** :math:`P = 0` and
  :math:`\theta = \theta_{in}` at the inlet do not fix the flow rate. A tiny
  pressure slope, multiplied by the large :math:`H^3` at the inlet, lets part
  of the oil flow back out. Upstream of the meniscus there is no pressure at
  all, so we also impose :math:`\mathrm{d}P/\mathrm{d}X = 0` at the inlet: this
  is the square in :math:`(1 + s)^2`.
- **The pressure output "died".** With :math:`\mathrm{ReLU}^2`, as in the
  paper, the output often starts negative everywhere and then gets no
  gradient: :math:`P` stays zero forever. :math:`\mathrm{softplus}^2` is never
  exactly flat, so a gradient always remains. But it becomes very small when
  :math:`N_P` is very negative, so training can still get stuck near
  :math:`P = 0`. The price: :math:`P` is never exactly zero, only very small,
  in the cavitated zones.
- **No scaling of the residual.** Dividing the residual by :math:`H^3`, as in
  the flooded case, makes errors near the inlet almost free, and the oil then
  disappears there.
- **A warm start.** As for the finite differences, the first guess matters.
  Before training, we fit :math:`\theta` to the oil simply carried along,
  :math:`\theta_0 = \max(1 - H_{\text{oil}}/H, 0)`, and :math:`P` to zero. No
  reference solution is used.

Training is slow: we use Adam with one fixed learning rate.

Results
-------

The figure compares the analytical solution, the finite differences and the
PINN trained with three different seeds (the seed only changes the random
starting weights).

.. plot:: ../figures/starved_pinn_vs_fd.py

The PINN finds the right shape: the pressure peak, the jump of
:math:`\theta` at the meniscus and the cavitated zones. But it is much less
accurate than the finite differences: the peak is too high, and the pressure
does not drop to zero sharply at :math:`X_a` and :math:`X_b`. The error on the
load (in the title of the figure) is much larger than for the finite
differences, and it changes from one seed to another.
One run takes minutes, against a fraction of a second for the finite
differences.

How many epochs are needed?
---------------------------

One epoch is one step of Adam on all the collocation points. To choose how
many epochs to run, we look at the loss during training, for the same three
seeds. The figure shows the loss at each epoch after the warm start. Adam
makes the loss jump up now and then for a few epochs: these are the spikes.

.. plot:: ../figures/starved_pinn_loss_vs_epochs.py

**Why the loss jumps up.** Adam divides each gradient by a running average of
its size. So even near the minimum, where the gradient is tiny, each weight
still moves by about one learning rate per epoch. The valley of our loss is very
narrow, so such a step can jump across it, and the loss goes up. The large
gradient this creates makes Adam's steps smaller, and the loss comes back down
within a few epochs. A smaller learning rate at the end of training would
avoid most of these jumps. To make sure the final network is not taken during a
jump, training keeps the weights with the lowest loss seen so far, not the
last ones.

The curves have three phases:

- **A plateau.** The loss first stays almost flat. The network is still close
  to its warm start: no pressure, oil simply carried along. This is one of the
  cheap wrong valleys described below.
- **A sudden drop.** At some point the pressure peak appears, and the loss
  falls by more than a factor of ten in a few thousand epochs. When this
  happens depends on the seed.
- **A slow tail.** After the drop, the loss keeps going down, but slowly:
  many more epochs give only a small gain in the loss.

So the number of epochs must be large enough to get past the drop for every
seed. After that, extra epochs cost a lot of time for little gain in the loss.

**The loss is not the error.** The loss only says how well the equations hold
at the collocation points. It does not say how close the PINN is to the true
solution. Two examples show why:

- The Reynolds equation and the Fischer-Burmeister condition hold for *every*
  amount of oil :math:`H_{oil}`. Only the inlet term, at a single point, picks
  our value. So a network can satisfy the physics almost perfectly for a
  slightly wrong amount of oil, and the loss barely sees it.
- The loss is a mean over all points. An error in a thin region, such as near
  the meniscus, adds almost nothing to it.

The finite differences show the same thing: Newton's method makes the residual
of the discrete equations almost zero on any grid, but the error against the
analytical solution still depends on the grid. So, for the same three seeds, we
also measure the error against the analytical solution during training, on a
fine grid that is not used for training. The error on :math:`\theta` leaves out
the points close to :math:`X_a`: there the exact :math:`\theta` jumps, a smooth
network cannot follow, and the largest error would only measure that one spot.

.. plot:: ../figures/starved_pinn_error_vs_epochs.py

The errors drop at the same time as the loss, when the pressure peak appears.
After the drop, they stay at about the same level, while the loss keeps going
down slowly. The sharp dips in the error on :math:`W` are not good moments
of training: the computed load passes from below the exact value to above it,
so the difference crosses zero for a short time.

So the error confirms the choice made from the loss: the training must get past
the drop for every seed. With this fixed learning rate, more epochs after that
do not make the PINN more accurate.


Why it is so hard
-----------------

A PINN does not solve the equations directly. It lowers a loss, step by step,
and stops in whatever valley it falls into. Here, there are many **cheap wrong
valleys**: states that break the physics a little bit everywhere, and so cost
almost nothing in the loss.

- **Oil can leak.** Losing a little oil at each point costs very little, while
  building the right pressure peak needs the whole network to change at once.
- **The solution has a jump.** :math:`\theta` jumps at the meniscus. A network
  made of smooth :math:`\tanh` functions can only approach a jump with a steep
  slope, and the error gathers there.
- **The terms compete.** The Reynolds equation, the Fischer-Burmeister
  condition and the inlet condition are added in one loss. Their weights change
  the result, and no choice works for every seed.

The finite differences do not have these problems: Newton's method solves the
discrete equations exactly, oil is conserved by construction, and the grid
handles the jump between two points.

Is Biboulet's technique better here?
------------------------------------

We tried Biboulet's combined unknown (:ref:`sec-fd-starved`) inside a PINN: a
network with a **single output** :math:`u`, with :math:`P = \max(u, 0)` and
:math:`\theta = \max(-u, 0)`. Complementarity then holds automatically and the
Fischer-Burmeister term disappears.

In a first quick test, it did worse: the pressure stayed zero everywhere. The
reason is simple. Where :math:`u < 0`, :math:`P = \max(u, 0)` is flat, so the
loss gives the network no hint that it should create pressure there. The trick
is excellent for Newton's method, which handles the switch between :math:`P`
and :math:`\theta` exactly. With gradient descent, it removes the gradient
exactly where it is needed.

Conclusion
----------

For this 1D problem, where the equation and the oil supply are known, the PINN
is far behind the finite differences, and making it better would cost a lot of
tuning for little gain. The next chapter (:ref:`sec-discussion`) explains
where the time goes, and why we do not expect 2D or time-dependent problems to
change this conclusion.
