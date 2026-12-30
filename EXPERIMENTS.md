# Experiments

A progressive log of building and scaling a decoder-only GPT model from scratch in PyTorch—from an untrained bigram baseline to a 10.8M-parameter Transformer trained on TinyStories V2.

## Summary

| Phase | Milestone | Dataset & Tokenizer | Params | Iters | Train Loss | Val Loss | Time |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| 1 | Bigram (untrained baseline) | Tiny Shakespeare (char, `V=65`) | 4,225 | 0 | — | 4.7974 | — |
| 2 | Bigram (trained) | Tiny Shakespeare (char, `V=65`) | 4,225 | 5,000 | 2.4570 | 2.4664 | — |
| 3 | + Single self-attention head | Tiny Shakespeare (char, `V=65`) | 7,553 | 10,000 | 2.3596 | 2.3771 | — |
| 4 | + Multi-head attention (`4` heads) | Tiny Shakespeare (char, `V=65`) | 7,553 | 10,000 | 2.1767 | 2.2208 | — |
| 5 | Mini GPT (`4L`, `128d`, `T=64`) | Tiny Shakespeare (char, `V=65`) | 816,705 | 10,000 | 1.6551 | 1.7917 | — |
| 6 | Scaled GPT (`6L`, `384d`, `T=256`) | Tiny Shakespeare (char, `V=65`) | 10,788,929 | 10,000 | 1.2611 | 1.5143 | ~36 min |
| 7 | + Weight tying, `bias=False`, 15k iters | Tiny Shakespeare (char, `V=65`) | 10,745,088 | 15,000 | 1.2429 | 1.5083 | ~58 min |
| 8 | + Cosine LR, AMP, SDPA, sampling | Tiny Shakespeare (char, `V=65`) | 10,745,088 | 7,000 | 1.1592 | 1.4873 | ~10 min |
| 9 | Scaled GPT on TinyStories (byte-level) | TinyStories V2 (UTF-8, `V=256`) | 10,818,432 | 20,000 | 0.5543 | 0.5589 (`0.8063 BPB`) | ~48 min |

---

## Tiny Shakespeare (Char-Level, `vocab_size = 65`)

### Phase 1 — Baseline Bigram (Untrained)

* **Architecture:** `embedding_table = 65 × 65` · `parameters = 4,225`
* **Setup:** `batch_size = 32` · `block_size = 8`
* **Results:** `loss_observed = 4.7974`

---

### Phase 2 — Baseline Bigram (Trained)

* **Architecture:** `embedding_table = 65 × 65` · `parameters = 4,225`
* **Training:** `batch_size = 32` · `block_size = 8` · `lr = 1e-2` · `iterations = 5,000`
* **Results:** `train_loss = 2.4570` · `val_loss = 2.4664`

**Sample Output**

```text
CExthy brid owindakis by bth

Hisen bobe d e.
S:
O:
IS:
Falatanss:
Wanthar u qur, vet?
F dilasoate awice my.

Hastarom oroup
Yowhthetof isth ble mil ndill, ath iree sengmin lat Heridrovets, and Win nghir.
Thanousel lind me l.
HAshe ce hiry:
Supr aisspllwhy.
Hurin's n Boopetelaves
MPOLI s, d mothak
```

---

### Phase 3 — Bigram + Single Attention Head

* **Architecture:** `n_embed = 32` · `n_head = 1` · `head_size = 32` · `wte = 65 × 32` · `wpe = 8 × 32` · `parameters = 7,553`
* **Training:** `batch_size = 32` · `block_size = 8` · `lr = 1e-3` · `iterations = 10,000`
* **Results:** `train_loss = 2.3596` · `val_loss = 2.3771`

**Sample Output**

```text
Whe thik bry cowi,
TAOLOLEOROKE NIGLO:
Bay doe.
S:
O-'ts mealilanss:
Want he uwear, vet?
F dilas ate awice my.

Hastaru zorou knowns, tof is heile mil; dill, bes iree sen cie lat Heridrovets, and Win ngarigoerabous lllind meal.
-hul, onchiry ptupr aiss hew ye wllin's normopeeelaves
Momy yu, dlilthak
```

---

### Phase 4 — Bigram + Multi-Head Attention

* **Architecture:** `n_embed = 32` · `n_head = 4` · `head_size = 8` (`32 // 4`) · `wte = 65 × 32` · `wpe = 8 × 32` · `parameters = 7,553`
* **Training:** `batch_size = 32` · `block_size = 8` · `lr = 1e-3` · `iterations = 10,000`
* **Results:** `train_loss = 2.1767` · `val_loss = 2.2208`

**Sample Output**

```text
Whe they bridcowd,
This by be madiren bube doe anth ther me?
I'd
My:
Waith foulque, vet?
Fedilad ane arcce my.

Ond a wizenou waowns
Moof is heice mil;
I lon,
Whin wels, I in lat Helid ovett, and to pord on you mesel lind me litlish, courly sptur baiss hiwey.

KING HIR BOLIZINO:
I whom.

I the to ke
```

---

### Phase 5 — Mini GPT (~0.8M)

* **Architecture:** `n_layer = 4` · `n_embed = 128` · `n_head = 4` · `head_size = 32` (`128 // 4`) · `wte = 65 × 128` · `wpe = 64 × 128` · `parameters = 816,705`
* **Training:** `batch_size = 32` · `block_size = 64` · `lr = 1e-4` · `dropout = 0.1` · `iterations = 10,000`
* **Results:** `train_loss = 1.6551` · `val_loss = 1.7917`

**Sample Output**

```text
Joost But wo there it grome comfe,' their bonw timemphice
Tears thus lord; bened to comedicious for charings to,
We this brick too frong himself.

QUEEN SIO:
So I thou for cave wish my mean rut not some: ever of fol
Porguite and stand and all
For one to sing's: 'tis and flangel of their with annow
T
```

---

### Phase 6 — Scaled GPT (~10.8M)

* **Architecture:** `n_layer = 6` · `n_embed = 384` · `n_head = 6` · `head_size = 64` (`384 // 6`) · `wte = 65 × 384` · `wpe = 256 × 384` · `parameters = 10,788,929`
* **Training:** `batch_size = 32` · `block_size = 256` · `lr = 1e-4` · `dropout = 0.2` · `iterations = 10,000` · `time = ~36 min`
* **Results:** `train_loss = 1.2611` · `val_loss = 1.5143`

**Sample Output**

```text
We have we would bed,
Here you on my iwn the firm of presently blanchs;
But thou art the king to die the power thy king,
And sea kill upon thy high friend love actard:
Ome, what one at then?

SICINIUS:
No, sir, you may a
Brid till I did all and with goodly half to hell,
Tell the world wicking spirit
```

---

### Phase 7 — Scaled GPT (~10.7M) + Weight Tying + `bias=False`

* **Architecture:** `n_layer = 6` · `n_embed = 384` · `n_head = 6` · `head_size = 64` (`384 // 6`) · `wte = 65 × 384` · `wpe = 256 × 384` · `parameters = 10,745,088`
* **Training:** `batch_size = 32` · `block_size = 256` · `lr = 1e-4` · `dropout = 0.2` · `iterations = 15,000` · `time = ~58 min (115 s / 500 iters)`
* **Results:** `train_loss = 1.2429` · `val_loss = 1.5083`

**Sample Output** (`prompt = "KING"`)

```text
KING RICHARD III:
Thou call consul. Welcome, would move it so;
Thou was quick? Though the unnature of his eye.

PAULINA:
Yes, he see you?

HUCIO:
I cannot it but that, I'ld meec Lauunt, if
I am a compassion of this moirest of the King At anointed self,
Say the facours of me.

VOLUMNIA:
Marry, pray parent!
I think your own contrary: Well, I do not spoke.

VOMPEY:
Madam, sir.
you stand I: peaced fair you were market!

PETRUCHIO:
Welcome, do, be other Dead on my court and not
That may had most needful
```

---

### Phase 8 — Scaled GPT (~10.7M) + Cosine LR Decay + AMP + SDPA + Sampling Controls

* **Architecture:** `n_layer = 6` · `n_embed = 384` · `n_head = 6` · `head_size = 64` (`384 // 6`) · `wte = 65 × 384` · `wpe = 256 × 384` · `parameters = 10,745,088`
* **Training:** `batch_size = 32` · `block_size = 256` · `max_lr = 6e-4` · `min_lr = 6e-5` · `warmup = 200` · `dropout = 0.2` · `iterations = 7,000` · `time = ~10 min (40 s / 500 iters)`
* **Results:** `train_loss = 1.1592` · `val_loss = 1.4873`

**Sample Output** (`prompt = "KING"`, `temperature = 0.9`, `top_k = 20`)

```text
KING EDWARD IV:
What, to desperate? what, when 'tis not, if he
I proved yielded.

CLARENCE:
I was; but forbear my new desert.
Good lords, God sweet damned is this mornows,
And then, of bloody and friends at my state,
Which is to all the pretty to the world.
For I have sworn not of him, my lord;
Strikely lords; say you are good no less.

KING RICHARD III:
No, good news not marry.
QUEEN ELIZABETH:
O, but the gods not so desperately!

KING HENRY VI:
Why then shows the gods of water for this,
Hath lose
```

---

## TinyStories V2

### Phase 9 — Scaled GPT (~10.8M) + TinyStories V2 (~327.7M Tokens) + Byte Encoding

* **Dataset & Tokenizer:** TinyStories V2 (`2.23B` train bytes / `22.5M` val bytes) · UTF-8 byte-level (`vocab_size = 256`)
* **Architecture:** `n_layer = 6` · `n_embed = 384` · `n_head = 6` · `head_size = 64` (`384 // 6`) · `wte = 256 × 384` · `wpe = 256 × 384` · `parameters = 10,818,432`
* **Training:** `batch_size = 64` · `block_size = 256` · `max_lr = 6e-4` · `min_lr = 6e-5` · `warmup = 400` · `dropout = 0.0` · `iterations = 20,000` (`~327.7M` tokens, `~14.7%` of 1 pass) · `time = ~48 min (73 s / 500 iters)`
* **Results:** `train_loss = 0.5543` (`train_bpb = 0.7997`) · `val_loss = 0.5589` (`val_bpb = 0.8063`)
* **Observations:**
  * Zero overfitting (`train_loss ≈ val_loss`) with `dropout = 0.0` throughout the run.
  * Clean grammar, spelling, and TinyStories cadence, though story details drift once earlier context scrolls past the 256-byte window (baseline for upcoming BPE comparison).

**Sample Output** (`prompt = "Once"`, `temperature = 0.7`, `top_k = 20`)

> Once upon a time, in a small town, there lived a little girl named Sue. She loved to play with her toys, but she also liked to share her toys with her friends. One day, Sue was playing with her toys from the street when she saw her friend.
>
> Sue wanted to play with her toys, but they did not have any friends. Sue tried to help her friends when she needed her help. They all worked together to pick up the toys and put them back in the box. The dry toys became friends, and they all learned that sharing a