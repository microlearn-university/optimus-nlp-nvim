return {

  {
    id          = '01_attention',
    file        = '01_attention.py',
    title       = 'Scaled Dot-Product Attention',
    description = 'The heart of the Transformer. Implement scaled_dot_product_attention(Q, K, V, mask): score every query against every key, scale, mask, softmax, then take a weighted sum of the values.',
    hints = {
      'scores = Q @ K.transpose(-2, -1) — every query dotted with every key, giving a [seq_len, seq_len] matrix of raw similarities.',
      "Scale by 1 / sqrt(d_k), where d_k = Q.shape[-1]. This keeps the softmax's gradients well-behaved as d_k grows.",
      'If a mask is given, use scores.masked_fill(mask, float("-inf")) BEFORE the softmax — masked positions become exp(-inf) = 0 afterwards.',
      'attn = torch.softmax(scores, dim=-1) turns each row into a probability distribution over keys; then output = attn @ V is the weighted blend of values. Return (output, attn).',
    },
  },

  {
    id          = '02_causal_mask',
    file        = '02_causal_mask.py',
    title       = 'The Causal Mask',
    description = "For language modeling, position i must not see positions > i — otherwise the model could 'cheat' by peeking at the answer. Implement build_causal_mask(seq_len), returning a boolean [seq_len, seq_len] mask that is True wherever attention should be blocked.",
    hints = {
      'You want True above the main diagonal (future positions) and False on/below it (past + present).',
      'torch.ones(seq_len, seq_len) gives you a square matrix of 1s to carve up.',
      'torch.triu(x, diagonal=1) keeps only the strictly-upper-triangular part of x — exactly the "future" entries — and zeroes out the rest.',
      'Finish with .bool() so the result is a proper True/False mask that scaled_dot_product_attention can pass straight to masked_fill.',
    },
  },

  {
    id          = '03_self_attention',
    file        = '03_self_attention.py',
    title       = 'Self-Attention as a Module',
    description = 'Wrap attention in an nn.Module that learns its own projections. Implement SelfAttention.__init__ (create q_proj, k_proj, v_proj as nn.Linear layers) and .forward (project x into Q, K, V, then call the provided attention()).',
    hints = {
      'Q and K live in a possibly-smaller "internal" space (d_internal) — that is what they are compared in. V stays in d_model, because the output of attention has to be addable back onto the residual stream.',
      'self.q_proj = nn.Linear(d_model, d_internal); self.k_proj = nn.Linear(d_model, d_internal); self.v_proj = nn.Linear(d_model, d_model)',
      'In forward: Q, K, V = self.q_proj(x), self.k_proj(x), self.v_proj(x) — then hand them to attention(Q, K, V, mask=mask) and return whatever it returns.',
    },
  },

  {
    id          = '04_feedforward',
    file        = '04_feedforward.py',
    title       = 'Position-wise Feedforward + Residual',
    description = 'Every Transformer block follows attention with a small two-layer MLP, added back via a residual connection. Implement add_and_feedforward(x, ff1, ff2): output = x + ff2(relu(ff1(x))).',
    hints = {
      'ff1 projects down to a hidden size, ff2 projects back — both are plain nn.Linear layers passed in for you.',
      'Apply a ReLU nonlinearity between them: F.relu(ff1(x)).',
      'The "+x" is the residual connection — it lets gradients (and information) skip the sublayer entirely, which is what makes very deep networks trainable. Do not forget it!',
      'output = x + ff2(F.relu(ff1(x)))',
    },
  },

  {
    id          = '05_transformer_block',
    file        = '05_transformer_block.py',
    title       = 'Assembling a Transformer Block',
    description = 'Now wire a full encoder layer: self-attention with a residual connection, then a feedforward sublayer with its own residual connection. Implement TransformerBlock.forward(x, mask).',
    hints = {
      'Step 1 — self-attention with residual: context, attn = self.self_attn(x, mask); res1 = x + context',
      'Step 2 — feedforward with residual, applied to res1 (NOT the original x): res1 + self.ff2(F.relu(self.ff1(res1)))',
      'Each sublayer reads from, and adds back onto, the running "residual stream" — the output of one sublayer is the input to the next.',
      'Return (output, attn) — callers need the attention map to chain layers and to visualize what the model attended to.',
    },
  },

  {
    id          = '06_positional_encoding',
    file        = '06_positional_encoding.py',
    title       = 'Sinusoidal Positional Encoding',
    description = 'Self-attention treats its input as an unordered set — without help, it cannot tell position 0 from position 7. Implement sinusoidal_positional_encoding(seq_len, d_model) using interleaved sine/cosine waves of geometrically-increasing wavelength.',
    hints = {
      'Build position = [0, 1, ..., seq_len-1] as a column vector, and i = [0, 2, 4, ...] as a row vector of even dimension-indices.',
      'angle = position / (10000 ** (i / d_model)) broadcasts into a [seq_len, d_model/2] grid — one angle per (position, frequency) pair.',
      'Even output columns get sin(angle); odd columns get cos(angle) of that SAME angle. Slicing with [:, 0::2] and [:, 1::2] lets you write into alternating columns.',
      'pe = torch.zeros(seq_len, d_model); pe[:, 0::2] = torch.sin(angle); pe[:, 1::2] = torch.cos(angle); return pe',
    },
  },

  {
    id          = '07_full_model',
    file        = '07_full_model.py',
    title       = 'The Full Forward Pass',
    description = 'Chain everything you have built into one model. Implement TinyTransformer.forward(token_ids): embed, add positional encoding, run through every TransformerBlock in sequence (collecting attention maps), project to class logits, and log_softmax.',
    hints = {
      'x = self.emb(token_ids) gives you [seq_len, d_model] embeddings; add positional info with x = x + self.pos_encoding[:x.shape[0]].',
      "Loop over self.layers, and crucially feed each layer's OUTPUT into the next layer's INPUT — that's what makes it a stack, not N independent layers looking at the same thing.",
      'Collect each (x, attn) pair as you go — attn_maps.append(attn) — you need all of them later for visualization.',
      'log_probs = F.log_softmax(self.output_layer(x), dim=-1); return log_probs, attn_maps',
    },
  },

  {
    id          = '08_training_step',
    file        = '08_training_step.py',
    title       = 'A Single Training Step',
    description = 'Training is the same five-operation loop, repeated: zero gradients, run the forward pass, compute the loss, backpropagate, and step the optimizer. Implement train_step(model, optimizer, loss_fn, token_ids, targets), returning the scalar loss as a float.',
    hints = {
      'Order matters: optimizer.zero_grad() FIRST — otherwise gradients from the previous step accumulate on top of the new ones.',
      'model(token_ids) returns (log_probs, attn_maps) — you only need log_probs here: pass it and targets to loss_fn.',
      'loss.backward() computes every parameter\'s gradient; optimizer.step() then nudges each parameter using those gradients and the learning rate.',
      'Return loss.item() — that pulls the plain Python float out of the loss tensor (the autograd graph is not something you want to keep around or return).',
    },
  },

  {
    id          = '09_capstone_letter_counting',
    file        = '09_capstone_letter_counting.py',
    title       = 'Capstone: Train a Letter-Counting Transformer',
    description = "Put it all to work on a real (if tiny) task: label each character with how many times it appears elsewhere in the string (capped at 2), then train a TinyTransformer end-to-end to predict those labels from raw text — and prove, with held-out data, that it actually learned to count.",
    hints = {
      'label_sequence: for each position i, you want min(2, <count of s[i] appearing in s[:i]>). s[:i].count(s[i]) gives exactly that count — no need to scan manually.',
      "train_letter_counter, step 1: turn each string into an (input, target) tensor pair. torch.LongTensor([vocab_index.index_of(c) for c in s]) for the input; torch.LongTensor(label_sequence(s)) for the target.",
      'Build exactly one TinyTransformer with the given hyperparameters, and exactly one optim.Adam(model.parameters(), lr=1e-3) — constructing fresh ones inside the epoch loop would reset all the learning each time!',
      'The training loop is just Exercise 8, repeated: for each epoch, for each (x, y) pair — zero_grad, forward, loss = loss_fn(log_probs, y), backward, step. Do this for every example, every epoch.',
      "To evaluate: switch to model.eval(), wrap in torch.no_grad(), argmax the log-probs at each position, and compare to the gold labels — accuracy is just (matches / total), returned as a plain float.",
    },
  },
}
