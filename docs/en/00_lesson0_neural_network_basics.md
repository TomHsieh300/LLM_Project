**English** | [繁體中文](../zh-TW/00_第0課_神經網路基礎.md)

# Lesson 0: Neural network basics (weight, bias, gradient descent)

> This lesson matches episodes 1 to 4 of 3Blue1Brown's *Neural Networks*. We suggest you watch the videos first, then read this lesson to lock in the ideas.
> Everything from Lesson 1 on is built on the three questions in this lesson: **What does a network look like? What is the loss? How are the parameters found?**

## Learning goals

- Know that a neural network is just "a function made of many weights and biases"
- Understand what the loss means
- Understand gradient descent: using the slope to find good parameters one step at a time
- Know that backpropagation is how the slopes are computed, and why it matters
- Run a training loop with only two parameters yourself

---

## 0.1 What is a neural network (episode 1)

A neuron does something simple. It takes a weighted sum of its inputs, adds a bias, and passes the result through a nonlinear function:

```
output = σ( w₁a₁ + w₂a₂ + ... + wₙaₙ + b )
```

- **weight (w)**: how much each input counts
- **bias (b)**: how strong the signal must be to count (a threshold)
- **σ (activation function)**: a nonlinear function. The video uses sigmoid. Modern networks mostly use ReLU or GELU

### Working through one example: should I go for a run today?

Think of the neuron as a small machine that makes a decision. It looks at three inputs, where 1 means "yes" and 0 means "no":

| Input | Meaning | Weight |
|---|---|---|
| a₁ | Is the weather nice? | w₁ = +2 |
| a₂ | Do I have time? | w₂ = +3 |
| a₃ | Am I tired? | w₃ = −4 |

- **Weight**: how much this input makes you want to go, or not want to go. A positive weight pushes you to go; a negative one pulls you back. The larger the absolute value, the bigger the effect.
- **Bias (b = −1)**: how much you want to go before looking at any input. A negative bias means you are a bit lazy to begin with and need enough reasons to head out.

**Step 1: take the weighted sum and add the bias to get a score.** The score can be any number.

**Step 2: σ turns the score into a "brightness" (the activation) between 0 and 1.** Sigmoid's shape: a large positive number → close to 1, 0 → 0.5, a large negative number → close to 0.

| Situation | (a₁, a₂, a₃) | Score | σ(score) | Meaning |
|---|---|---|---|---|
| Nice weather, have time, not tired | (1, 1, 0) | 2 + 3 + 0 − 1 = 4 | 0.98 | Almost certainly go |
| Nice weather, have time, tired | (1, 1, 1) | 2 + 3 − 4 − 1 = 0 | 0.50 | Undecided |
| Nice weather, no time, tired | (1, 0, 1) | 2 + 0 − 4 − 1 = −3 | 0.05 | Almost certainly stay home |

**Why the bias is a threshold:** change b from −1 to −5 (a very lazy person). The first situation's score becomes 2 + 3 − 5 = 0, so σ = 0.5. Everything is in favor, and they are still only undecided. The more negative the bias, the more evidence the neuron needs before it lights up.

**Back to the handwritten digits in the video:**
- The inputs a₁…a₇₈₄ are the brightness (0 to 1) of each pixel in a 28×28 image.
- Put positive weights where a short stroke would be and negative weights around it, and the neuron becomes a detector for "is there a stroke here?"
- The bias decides how high the score must be to count as a real stroke rather than noise.

In one sentence: **the weights decide what to look at, the bias decides how strict to be, and σ turns the result into a brightness between 0 and 1.** Nobody sets these weights and biases by hand. The computer finds them during training (section 0.3).

(ReLU is even simpler: a negative score becomes 0, and a positive score passes through unchanged. The idea is the same: it decides whether the neuron lights up, and how much.)

### From one neuron to a whole network

A layer has many neurons, and the whole layer can be written as one matrix operation: `σ(W·a + b)`. In PyTorch this is `nn.Linear` plus an activation.

**Example: two neurons in the same layer, looking at the same three inputs.**

- Neuron 1, "want to go for a run": the example above, with weights (2, 3, −4) and bias −1.
- Neuron 2, "want to stay home and watch a movie": weights (−1, 2, 3) and bias −2. Nice weather counts against it; having time and being tired both count for it.

Today the weather is nice, I have time, and I am tired, so a = (1, 1, 1). One neuron at a time:

```
Neuron 1: 2×1 + 3×1 + (−4)×1 + (−1) = 0  → σ(0) = 0.50
Neuron 2: (−1)×1 + 2×1 + 3×1 + (−2) = 2  → σ(2) = 0.88
```

Write each neuron's weights as a row and stack the rows. That is the matrix W:

```
        weather  time  tired
W = [      2       3    −4  ]   ← neuron 1
    [     −1       2     3  ]   ← neuron 2

a = [1, 1, 1]   b = [−1, −2]
```

The rule for the matrix product W·a is "multiply each row by a element by element, then add". That is exactly each neuron taking its own weighted sum:

```
W·a     = [2+3−4, −1+2+3] = [1, 4]
W·a + b = [0, 2]
σ(...)  = [0.50, 0.88]    ← σ is applied to each number separately
```

The result is the same as computing one neuron at a time. **Each row of W is one neuron, b holds each neuron's own bias, and one matrix operation computes the whole layer.**

You can also write each neuron as a **column**. That is the same matrix transposed (rows become columns):

```
               neuron 1  neuron 2
weather a₁ [      2        −1    ]
time    a₂ [      3         2    ]
tired   a₃ [     −4         3    ]
```

Now the input a is written as a row and multiplied from the left: a·Wᵀ = [1, 4]. Each column is multiplied by a element by element and added up, and the result is the same. Both forms are correct; only the order of multiplication differs. PyTorch's `nn.Linear(3, 2)` stores the first form (its weight has shape 2×3, one row per neuron) and computes with the second: `a @ W.T + b`.

Why write it as a matrix:

- **It is short.** A layer with 1,000 neurons is still the single line `σ(W·a + b)`.
- **GPUs are very good at matrix multiplication.** All the neurons are computed at the same time instead of one by one.
- **This layer's output is the next layer's input.** [0.50, 0.88] can go straight in as the next layer's a and be multiplied by the next layer's W.

In the video's handwritten digit network, the first layer has 784 pixel inputs and 16 neurons, so W is 16×784: 12,544 weights, plus 16 biases.

Stack many layers and you get a neural network.

### Many layers, and the result comes at the end

Add one more layer after the one above and you have a two-layer network:

```
inputs (3)             layer 1 (hidden layer)        layer 2 (output layer)
(not a layer)          2 neurons                     3 choices
nice weather ─┐        ┌→ want to run ───┐          ┌→ go for a run
have time    ─┼→ W₁,b₁ ┤                 ├─→ W₂, b₂ ┼→ watch a movie
tired        ─┘        └→ want to stay ──┘          └→ sleep
```

**How to count layers:** a layer is something with its own set of weights that computes `W·a + b`. The inputs are just numbers you put in. They have no weights, so they are not a layer. There are two sets of weights here, W₁ and W₂, so this is a two-layer network: 1 hidden layer + 1 output layer. The middle layer is called a **hidden layer** because you only see the inputs and the final answer, never this layer.

People do not all count the same way, so don't be thrown by different layer counts:

| How you count | Running example | The video's digit network |
|---|---|---|
| Every column of circles (including inputs) | 3 layers | 4 layers |
| Only layers with weights (this lesson) | 2 layers | 3 layers |
| Only hidden layers | 1 layer | 2 layers |

The video says the digit network has "two hidden layers", which is the third way of counting.

- **Layer 1 (hidden layer)** is the example above. It turns the three raw inputs into two more meaningful numbers: "want to run" and "want to stay home".
- **Layer 2 (output layer)** has one neuron per choice. It does not look at the raw inputs. It looks at layer 1's outputs:

| Choice | Weights (on want to run, want to stay) | Bias |
|---|---|---|
| Go for a run | (4, −2) | 0 |
| Watch a movie | (−1, 3) | 0 |
| Sleep | (−2, 2) | 0.5 |

The last layer usually does not use sigmoid. It uses **softmax**, which turns a few scores into probabilities that add up to 1 (it comes back in lessons 3 and 6).

Below are **two examples for the same network**: two different days with different inputs. They are not layer 1 and layer 2. **Each example goes through both layers**, from the inputs all the way to the answer.

**Situation 1: nice weather, have time, tired (1, 1, 1)**

```
layer 1:        [want to run, want to stay] = [0.50, 0.88]
layer 2 scores: run 0.24, movie 2.14, sleep 1.26
softmax:        run 10%, movie 64%, sleep 27%   → "watch a movie"
```

Now go one layer at a time. In each figure only the part being computed is bright and the rest is faded; the box underneath writes out that step's arithmetic.

![Step 1: use the inputs and W₁ to compute layer 1's two numbers](../images/lesson0_two_layer_case1_step1_en.svg)

Layer 1 gives [0.50, 0.88]. These two numbers are layer 2's input; the three original inputs are not used after this:

![Step 2: use layer 1's outputs and W₂ to compute layer 2's three scores](../images/lesson0_two_layer_case1_step2_en.svg)

Finally, softmax turns the three scores into probabilities:

![Step 3: softmax turns the scores into probabilities, and "watch a movie" is highest](../images/lesson0_two_layer_case1_step3_en.svg)

Put the three steps together and you get the full picture:

![The two-layer network in situation 1: each line is labeled with its weight, and each circle shows that neuron's output](../images/lesson0_two_layer_case1_en.svg)

**Situation 2: nice weather, have time, not tired (1, 1, 0)**

```
layer 1:        [want to run, want to stay] = [0.98, 0.27]
layer 2 scores: run 3.39, movie −0.18, sleep −0.93
softmax:        run 96%, movie 3%, sleep 1%     → "go for a run"
```

Again, one layer at a time. "Tired" is 0, so its two lines are drawn faint and dashed: anything times 0 is 0, so they have no effect.

![Situation 2, step 1: tired is 0, so layer 1 becomes 0.98 and 0.27](../images/lesson0_two_layer_case2_step1_en.svg)

Layer 1 is now [0.98, 0.27]: "want to run" went up and "want to stay" went down. Layer 2 computes its scores from these two new numbers:

![Situation 2, step 2: use 0.98 and 0.27 to compute layer 2's three scores](../images/lesson0_two_layer_case2_step2_en.svg)

Finally, softmax turns the scores into probabilities:

![Situation 2, step 3: after softmax, "go for a run" is 96%](../images/lesson0_two_layer_case2_step3_en.svg)

Put the three steps together:

![The two-layer network in situation 2: "tired" is 0, so its lines have no effect](../images/lesson0_two_layer_case2_en.svg)

Compare the two figures. The weights and biases are exactly the same; only the input "tired" changed from 1 to 0. Its two lines (−4 and +3) no longer have any effect, layer 1 changes from [0.50, 0.88] to [0.98, 0.27], and layer 2's answer changes from "watch a movie" to "go for a run".

(The percentages are rounded, so they may not add up to exactly 100%.)

That is what "many layers, and the result comes at the end" means:

- The earlier layers turn the raw inputs, step by step, into more useful features.
- The last layer has one neuron per choice and scores the choices from those features.
- Softmax turns the scores into probabilities, and the highest one is the answer.

Every layer uses the same formula, and each layer's output is the next layer's input.

**A common mix-up: is every layer's output a probability?** No, only the last layer's.

| | Output | Sum | What it is |
|---|---|---|---|
| Layer 1 (hidden layer) | want to run 0.50, want to stay 0.88 | 1.38 | two independent brightness values |
| Layer 2 (output layer) | run 10%, movie 64%, sleep 27% | ≈ 100% | a set of competing probabilities |

- **Middle layers**: each neuron answers its own question. Both can be high at the same time, or both low. Sigmoid squeezes each number into 0 to 1 on its own; it does not make them add up to 1.
- **Output layer**: softmax looks at all the scores together and turns them into probabilities. When one choice goes up, the others must go down, because the total is always 1. That is what lets the network answer "which one do I pick?"

So a "layer" is just a group of neurons side by side, computed at the same time. They look at the same input, each outputs one number, and that row of numbers goes to the next layer. In a language model, the dozens of middle layers are just rows of numbers; only the last layer becomes probabilities for the next token.

**How this maps to real networks:**

- The handwritten digit network in the video: 784 pixels go in, pass through two hidden layers of 16 neurons each, and the 10 neurons of the output layer stand for 0 to 9. The brightest one is the answer.
- A language model works the same way. The input is a piece of text (turned into numbers), there are many layers in the middle, and the last layer has one neuron per token in the vocabulary. Given "Welcome! Please have a", the most likely next word might be "seat".

The video describes a hope: that the middle layers learn strokes, loops and similar features, layer by layer. It also shows that a trained network does not necessarily end up that tidy. "Want to run" and "want to stay home" above were set by hand to make the example easy to follow. In a real network, training decides what the middle layers stand for.

> Why do we need σ at all? Without it, every layer is just a matrix multiplication. Even 100 stacked layers can be merged into one matrix, so the depth is wasted. σ stops the layers from merging, and that lets the network represent complex functions.

**Key point:** the whole network is one function. Input goes in, output comes out, and the "shape" of the function is set by all the weights and biases.
The handwritten digit network in the video has 13,002 parameters. The GPT in this project has about 800,000. GPT-3 has 175 billion. The idea is exactly the same. Only the count differs.

## 0.2 Loss: how wrong are we (first half of episode 2)

So far, we set the running example's weights by hand. A real network does not know the answer at the start: its parameters are random, so its output is of course garbage. It has to learn from **correct answers**. We need one number that measures "how wrong". That number is the **loss**.

The video's approach: subtract the correct answer from the network's output, square it, and add everything up.

**Let's compute it for the running example.** In situation 1 (nice weather, have time, tired), the network said "watch a movie" with 64%. Suppose you **actually went for a run** that day. The correct answer is (go for a run 1, watch a movie 0, sleep 0):

| | Go for a run | Watch a movie | Sleep |
|---|---|---|---|
| Network says | 0.095 | 0.640 | 0.265 |
| Correct answer | 1 | 0 | 0 |
| Difference squared | (0.095 − 1)² = 0.82 | (0.640 − 0)² = 0.41 | (0.265 − 0)² = 0.07 |

Add the three: **loss ≈ 1.30**.

![Loss: the differences between the network's answer and the correct answer, squared and added up](../images/lesson0_loss_en.svg)

- The more wrong the network's guess, the bigger the loss.
- If the network said "go for a run" with 96% (as in situation 2), the loss would be only about 0.0025.
- A perfect answer gives loss = 0.

**The loss is a score for "how wrong".** Training is about making it smaller.

The inputs and the correct answer are fixed. The only things the network can change are its weights and biases. The running example has 17 of them: 6 in W₁, 2 in b₁, 6 in W₂ and 3 in b₂. **Change the weights and the loss changes.**

So the loss is a function: **its input is all the parameters, its output is one number**. The goal of training fits in one sentence:

> Find the set of parameters that makes the loss as small as possible.

Nobody "solves" this equation. You cannot solve for 13,002 unknowns. We use the clumsy method below, but it works.

## 0.3 Gradient descent: walking downhill (second half of episode 2)

### Start by trying: nudge it and see which way the loss moves

How should we change the 17 parameters so the loss goes down? The most direct way: **move one weight at a time, by a tiny amount, and see whether the loss goes up or down.**

Continuing the example above (situation 1, correct answer "go for a run", loss = 1.2979):

| Which weight | Loss before | After adding 0.01 to this weight | Change in loss | Conclusion |
|---|---|---|---|---|
| want to run → go for a run (was 4) | 1.2979 | 1.2967 | down | this weight should go **up** |
| want to stay → watch a movie (was 3) | 1.2979 | 1.3007 | up | this weight should go **down** |

Divide the change in loss by the change in the weight and you get the **slope**:

- First one: −0.0012 ÷ 0.01 ≈ −0.12
- Second one: +0.0028 ÷ 0.01 ≈ +0.28

The **sign** of the slope gives the direction: negative means increasing the weight lowers the loss; positive means decreasing it lowers the loss. The **size** of the slope tells you how strongly that weight matters.

That is what the gradient is. Next, look at just one parameter to make "walking downhill" clear.

### The one-parameter case

Suppose there is only one weight `w`. Plot the loss as a curve, with w on the horizontal axis and loss on the vertical axis. You stand at some point on the curve and want to walk to the bottom of the valley.

**The gradient is the slope under your feet.**

```
slope > 0 → the curve goes up to the right   → walk left  (decrease w), loss gets smaller
slope < 0 → the curve goes down to the right → walk right (increase w), loss gets smaller
```

So the rule is always: **take a small step in the opposite direction of the slope**.

```
w_new = w_old − learning_rate × slope
```

The `learning_rate` sets how big each step is.

### An example you can compute

The model is `prediction = w × x`. The data is x = 2 with correct answer y = 6 (so w should be 3). The loss is the squared error:

```
loss  = (2w − 6)²
slope = d(loss)/dw = 2·(2w − 6)·2 = 8w − 24
```

Start from w = 0 with learning rate = 0.05:

| Step | w | slope = 8w − 24 | update: w − 0.05 × slope |
|---|---|---|---|
| 0 | 0 | −24 | 0 + 1.2 = 1.2 |
| 1 | 1.2 | −14.4 | 1.2 + 0.72 = 1.92 |
| 2 | 1.92 | −8.64 | 2.35 |
| 3 | 2.35 | −5.18 | 2.61 |
| … | … | … | slowly approaches 3 |

Plot the loss and you get a valley with its bottom at w = 3. Each step walks down the slope:

![The loss valley: start at w = 0, step against the slope each time, and get closer to the bottom at w = 3](../images/lesson0_loss_valley_en.svg)

Notice that the steps get smaller. Where the slope is steep, the slope value is large and one step goes far. Near the bottom the ground is flatter, the slope is smaller, and so are the steps.

Nobody "solved for" w = 3. Each step we just look at the slope and walk down a little. Repeat a few dozen times and we get there.

### The many-parameter case

With 13,002 parameters, the loss is not a curve. It is a 13,002-dimensional landscape that you cannot draw. But the method is **exactly the same**:

1. Compute one slope for **each** parameter: "if we hold every other parameter still and move only this one, how does the loss change?" This is the partial derivative ∂loss/∂w.
2. Line up all the slopes in a row. That is the **gradient**. The long vector in the video is this.
3. Each parameter follows the same rule on its own: `w_new = w_old − learning_rate × its own slope`.

**The bias gets no special treatment.** It is just another parameter. Its slope is computed and it is updated the same way.

When the video says "the negative gradient tells you which way to nudge each parameter, and by how much", this is what it means: the sign of the slope sets the direction, and its size sets the step.

### Back to the running example: the network learns to pick the run

Apply this to the running example's 17 parameters (situation 1, correct answer "go for a run", learning rate = 1). Each step: compute the loss → compute 17 slopes → each of the 17 parameters takes a small step against its own slope.

| Step | Loss | Network's probability for "go for a run" |
|---|---|---|
| 0 (start) | 1.30 | 10% |
| 1 | 0.25 | 59% |
| 2 | 0.0045 | 95% |
| 40 | 0.0008 | 98% |

![Each step of gradient descent: the probability of "go for a run" rises and the loss falls](../images/lesson0_training_steps_en.svg)

Nobody told the network "change this weight to that value". It just kept repeating "look at the slopes, take a small step downhill", and it learned to pick "go for a run" in this situation. **That is training.**

In one sentence: **the loss is "how wrong", the gradient is "which way to adjust each parameter", and gradient descent is "adjust by a small step, and repeat many times".**

(Here we train on a single example, so the network only learns this one case. Real training uses many different examples so the network learns a general rule; lesson 5 covers that.)

## 0.4 Backpropagation: how the slopes are computed (episodes 3 and 4)

For the one-parameter example you can work out the derivative by hand. But with 13,002 parameters across several stacked layers, doing it by hand is impossible. The "nudge it and see" method from section 0.3 is too slow as well: each parameter needs one extra run of the network, so millions of parameters would need millions of runs.

**Backpropagation** computes the slopes of all the parameters in **one trip backward from the loss**.

### The core idea: effects pass through layer by layer, and the ratios multiply

A weight does not affect the loss directly. Its effect goes through a chain:

```
a weight in W₁ → want-to-run score → σ → want to run (0.50) → layer 2's three scores → softmax → loss
```

Think of gears. If gear A turns once, B turns twice; if B turns once, C turns 3 times. Then one turn of A turns C 2 × 3 = 6 times. **Multiply the ratio of each link, and you get the ratio of the whole chain.** This is the **chain rule** from calculus.

A slope is exactly this ratio: "if this number moves a little, how many times as much does the loss move?" Backpropagation **starts at the loss and works out the ratios one link at a time, going backward**.

### Working backward for real (situation 1, correct answer "go for a run")

The four figures below show the same network, but the direction is reversed: the arrows point left, and the purple numbers are slopes. We go back one stop at a time.

**Stop 1: slopes of layer 2's three scores.** This is the first step back from the loss (PyTorch handles the softmax and loss part). The slope for "go for a run" is negative: raising its score makes the loss smaller. That makes sense, because "go for a run" is the correct answer.

![Backward stop 1: slopes of layer 2's three scores](../images/lesson0_backprop_step1_en.svg)

**Stop 2: slopes of W₂.** There is just one rule: **a weight's slope = the slope of the neuron at the line's end × the number coming in at the line's start.** For example, "want to run → go for a run": −0.247 × 0.50 = −0.124. That matches the −0.12 we got in section 0.3 by "adding 0.01 and seeing", but this time we did not rerun the network. One multiplication was enough.

![Backward stop 2: the slope of every weight in W₂](../images/lesson0_backprop_step2_en.svg)

**Stop 3: back to layer 1, then through σ.** "Want to run" connects to three outputs, so the effects along the three paths add up. Each path is "that line's weight × the slope at its end". This is what "backward" means: in the forward pass, numbers flow forward along the lines and get multiplied by the weights; in the backward pass, slopes flow back along **the same lines**, also get multiplied by the weights, and are added up. Then we pass through σ. σ is one more gear: at 0.50 its ratio is 0.50 × (1 − 0.50) = 0.25, so we multiply by 0.25.

![Backward stop 3: slopes flow back along W₂ to layer 1, then through σ](../images/lesson0_backprop_step3_en.svg)

**Stop 4: slopes of W₁.** Same rule as stop 2: the slope at the line's end (layer 1's score) × the input coming in at the line's start. In this example all three inputs are 1, so the three lines into the same neuron have the same slope.

![Backward stop 4: the slope of every weight in W₁](../images/lesson0_backprop_step4_en.svg)

The biases work the same way: a bias's slope is just the slope of its neuron's score, because the bias is added in "times 1". That covers all 17 parameters, and gradient descent takes it from there.

### Why it is fast: intermediate results are reused

Look at the "slope of want to run" from stop 3. All three lines into "want to run" in W₁ use it. **Each intermediate number's slope is computed once and reused by every line before it.** So one trip backward costs about as much as one trip forward (the forward pass):

| Method | 17 parameters | Millions of parameters |
|---|---|---|
| Nudge it and see | 17 extra runs of the network | millions of extra runs |
| Backpropagation | 1 trip backward | 1 trip backward |

In one sentence: **the forward pass carries numbers from the input to the loss; the backward pass carries slopes from the loss back along the same lines, multiplying by each link's ratio on the way.**

Episode 4 covers the math details of episode 3. Getting the rough idea is enough. **You don't need to be able to derive it yourself.** In PyTorch this whole step is one line:

```python
loss.backward()   # computes .grad for every parameter
```

You write the forward pass, and PyTorch computes the backward pass for you.

## 0.5 The whole training loop

Put it all together. Training any neural network is these four steps, repeated thousands of times:

```
① forward: use the current parameters to compute the prediction, then the loss
② backward: compute the slope (gradient) of every parameter
③ update: move every parameter a small step against its slope
④ clear the slopes, go back to ①
```

Nothing here is new. It is the previous three sections joined in order:

| Step | What it does | Covered in |
|---|---|---|
| ① forward | Compute the prediction with the current parameters, then the loss | 0.1 how the network computes, 0.2 loss |
| ② backward | Compute the slope of every parameter | 0.4 backpropagation |
| ③ update | Move every parameter a small step against its slope | 0.3 gradient descent |
| ④ clear the slopes | Reset the slopes to zero for the next round | New, explained below |

**Doing the four steps once is one round, also called one training step.**

### One round, for real

Take `lesson0_gd.py` from the hands-on part. The data is 5 points from `y = 2x + 1`:

| x | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| correct answer y | 1 | 3 | 5 | 7 | 9 |

The model is `prediction = w × x + b`. It starts at w = 0, b = 0, with learning rate 0.05. The program does not know the answer is w = 2, b = 1. It has to find it.

**① forward**: w and b are both 0, so all 5 predictions are 0. Square the differences and take the average:

```
loss = (1² + 3² + 5² + 7² + 9²) ÷ 5 = 165 ÷ 5 = 33
```

**② backward**: `loss.backward()` computes the two slopes.

```
slope of w = −28    slope of b = −10
```

Both are negative, so making w and b bigger lowers the loss. That makes sense: every prediction is 0, which is too small.

#### Where −28 and −10 come from

There are two ways to get them, and they agree.

**Method 1: nudge a little and watch the loss (the approach from section 0.3)**

Change w from 0 to 0.01 (b stays put). The predictions become `0.01 × x`:

| x | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| prediction | 0 | 0.01 | 0.02 | 0.03 | 0.04 |
| correct answer | 1 | 3 | 5 | 7 | 9 |
| difference² | 1 | 8.9401 | 24.8004 | 48.5809 | 80.2816 |

loss = 163.603 ÷ 5 = 32.7206, which is 0.2794 less than the original 33.

```
slope of w ≈ change in loss ÷ size of the nudge = −0.2794 ÷ 0.01 ≈ −28
```

Change b from 0 to 0.01 (w stays put). All 5 predictions become 0.01, and loss = 32.9001, which is 0.0999 less.

```
slope of b ≈ −0.0999 ÷ 0.01 ≈ −10
```

That is what a slope means: **nudge this parameter up a little, see how much the loss changes, and divide by the size of the nudge.** A negative slope means the loss goes down when the parameter goes up.

**Method 2: compute it with a formula (what `loss.backward()` actually does)**

The loss is an average over the 5 points:

```
loss = average( (prediction − answer)² ),  where prediction = w × x + b
```

Take the derivative with respect to w and b (the derivative of a square is "2 × what's inside"):

```
slope of w = average( 2 × (prediction − answer) × x )
slope of b = average( 2 × (prediction − answer) × 1 )
```

At the start w = b = 0, so every prediction is 0. Point by point:

| x | prediction − answer | 2 × difference | × x (for w) | × 1 (for b) |
|---|---|---|---|---|
| 0 | −1 | −2 | 0 | −2 |
| 1 | −3 | −6 | −6 | −6 |
| 2 | −5 | −10 | −20 | −10 |
| 3 | −7 | −14 | −42 | −14 |
| 4 | −9 | −18 | −72 | −18 |
| **sum** | | | **−140** | **−50** |
| **÷ 5** | | | **−28** | **−10** |

What the table shows:

- **2 × difference**: the further off a point is, the harder it pushes. The point whose answer is 9 is off by 9, so it pushes hardest.
- **w also gets multiplied by x**: w's job is "multiply by x", so points with a bigger x affect w more. The point with x = 0 has no effect on w at all, so its cell is 0.
- **b gets multiplied by 1**: b does the same thing to every point, it just "adds on".

This is the rule from stop 2 of section 0.4: **a weight's slope = the slope of the neuron at the line's end × the number coming in at the line's start.** Here the line's end is the prediction, and each point's slope there is 2 × difference (averaged over the 5 points at the end). The number coming in is x. As in section 0.4, the bias is added in "times 1", so it gets multiplied by 1.

`loss.backward()` does Method 2 automatically. Method 1 is a way to check it.

#### Back to round 1

**③ update**: take a small step against the slope.

```
w = 0 − 0.05 × (−28) = 1.4
b = 0 − 0.05 × (−10) = 0.5
```

**④ clear the slopes**: reset −28 and −10 to zero. Why this is needed is explained below.

![The training loop: four steps per round](../images/lesson0_training_loop_en.svg)

Then go back to ① and do it again with the new w = 1.4, b = 0.5. Round after round:

| Round | w | b | loss |
|---|---|---|---|
| 0 | 0 | 0 | 33 |
| 1 | 1.4 | 0.5 | 3.61 |
| 2 | 1.86 | 0.67 | 0.41 |
| 40 | 2.028 | 0.921 | 0.0021 |
| 200 | 2.000 | 0.999 | 0.0000 |

Nobody told the program the answer. It just repeated the four steps and found w = 2, b = 1.

### Matching it to the code

The loop in `lesson0_gd.py` is exactly these four steps:

```python
for step in range(...):
    pred = w * x + b                  # ① forward: the prediction
    loss = ((pred - y) ** 2).mean()   # ① forward: the loss (average of 5)
    loss.backward()                   # ② backward: computes w.grad, b.grad
    w -= lr * w.grad                  # ③ update
    b -= lr * b.grad
    w.grad.zero_()                    # ④ clear the slopes
    b.grad.zero_()
```

(In the real file, ③ and ④ sit inside `with torch.no_grad():`. It means "these lines only change numbers, don't track them for slopes".)

### Why clear the slopes

**First, one fact: `.grad` is a box that adds up.**

Every parameter has a box next to it, `w.grad`, that holds its slope. When `loss.backward()` computes a new slope, it **does not write it into the box over the old one. It adds it to what is already there**:

```
w.grad = what was already in the box + the slope computed this round
```

③ update only looks at the box: `w -= 0.05 × w.grad`. So if the box is never emptied, ③ does not use "this round's slope". It uses "the sum of every round's slope so far".

Here are the first 4 rounds of `lesson0_gd.py`, both ways. Only w is shown; b behaves the same way.

**Cleared: each round uses only its own slope**

| Round | w this round | loss | true slope this round | number in the box | w after the step |
|---|---|---|---|---|---|
| 1 | 0 | 33 | −28 | −28 | 1.40 |
| 2 | 1.40 | 3.61 | −9.2 | −9.2 | 1.86 |
| 3 | 1.86 | 0.41 | −3.0 | −3.0 | 2.01 |
| 4 | 2.01 | 0.06 | −1.0 | −1.0 | 2.06 |

The closer w gets to 2, the smaller the slope and the smaller the step, so w settles near 2.

**Never cleared: the box fills up with old slopes**

| Round | w this round | loss | true slope this round | number in the box | w after the step |
|---|---|---|---|---|---|
| 1 | 0 | 33 | −28 | −28 | 1.40 |
| 2 | 1.40 | 3.61 | −9.2 | −28 − 9.2 = **−37.2** | **3.26** |
| 3 | 3.26 | 10.4 | **+15.8** | −37.2 + 15.8 = **−21.4** | **4.33** |
| 4 | 4.33 | 38.2 | **+30.2** | −21.4 + 30.2 = +8.8 | 3.89 |

Round by round:

- **Round 2**: this round's slope is only −9.2, meaning "go up a little more". But the box still holds −28 from round 1, so it becomes −37.2, a step 4 times too big. w jumps from 1.40 to 3.26, past 2.
- **Round 3**: w = 3.26 is too big, so this round's slope is **+15.8**, meaning "w should go down". But the box holds −21.4, still negative, so ③ pushes w **up** again, to 4.33. **This round's slope says down, yet w goes up**, because the old slopes outweigh the new one.
- **Round 4**: w = 4.33 is even worse, and this round's slope is +30.2. The box finally turns positive, but only +8.8, so w only comes back to 3.89.

The box always mixes in every earlier round's slope, so it reacts too late: it keeps pushing when it should stop, and once w overshoots it cannot pull it back. w keeps swinging back and forth around 2, and at round 200 the loss is still 29. The red line in the chart below is that swinging:

![Clearing the slopes vs forgetting to](../images/lesson0_training_curves_en.svg)

**A slope tells you which way to go from where you are now.** Last round's slope was computed at last round's position, and once you move it no longer applies. So every round ends by emptying the box, and the next round uses only the slope for its own position.

(Why does PyTorch add instead of replace? Sometimes you deliberately call `backward()` several times to add up slopes before taking one step. That is an advanced technique for later. For lesson 0, just remember to clear every round.)

### The small example is the same as real training

| | Parameters | Data per round | Rounds |
|---|---|---|---|
| `lesson0_gd.py` | 2 (w, b) | 5 points | 200 |
| The running example (section 0.3) | 17 | 1 situation | 40 |
| `train.py` training the GPT | about 800,000 | a batch of text | thousands |

The scale is very different, but every round is the same four steps. **No matter how big the model, training is this loop.**

This is the whole skeleton of `train.py`. Lesson 5 comes back to it.

---

## Hands-on

This example has only one weight and one bias, and the data comes from `y = 2x + 1`. Watch how w and b are found:

```bash
python lesson0_gd.py
```

```
step   0 | w =  0.000 | b =  0.000 | loss = 33.0000
step  40 | w =  2.028 | b =  0.921 | loss = 0.0021
step  80 | w =  2.008 | b =  0.976 | loss = 0.0002
step 120 | w =  2.002 | b =  0.993 | loss = 0.0000
step 160 | w =  2.001 | b =  0.998 | loss = 0.0000
step 200 | w =  2.000 | b =  0.999 | loss = 0.0000
```

Open `lesson0_gd.py`. The loop is the four steps from section 0.5. `loss.backward()` computes `w.grad` and `b.grad`, then `w -= lr * w.grad` steps the opposite way.

Now try two other learning rates:

```bash
python lesson0_gd.py --lr 0.5
```

```bash
python lesson0_gd.py --lr 0.001
```

### Exercises

1. What happens with `--lr 0.5`? Why?
2. With `--lr 0.001`, where do w and b stop after 200 steps? How can you get it to reach the answer?
3. Compute by hand with the formula from section 0.3: model `prediction = w × x`, x = 2, y = 6, start from w = 5, learning rate = 0.05. What is w after two steps?
4. Change the data in `lesson0_gd.py` to `y = -3 * x + 2` and change nothing else. Can it find the answer?

<details>
<summary>Answers</summary>

1. The loss becomes inf and then nan. Each step is too big, so it jumps to the other side of the valley, higher than where it started. The next step is even bigger, and it bounces back and forth until the numbers blow up. This is the "loss becomes nan → lower the learning rate" tip from Lesson 5.
2. About w = 1.94, b = 0.72, with a loss of still 0.17. The steps are too small to get there in 200 steps. Increase `--steps` (for example to 5000) or increase lr. Either works.
3. slope = 8w − 24. At w = 5: slope is 16, w → 5 − 0.8 = 4.2. At w = 4.2: slope is 9.6, w → 4.2 − 0.48 = 3.72. It is moving toward 3.
4. Yes. w moves toward −3 and b toward 2. Gradient descent does not know or care what the answer is. It only looks at the slope.

</details>

**Next lesson** → [Lesson 1: What is a language model](01_what_is_a_language_model.md)
