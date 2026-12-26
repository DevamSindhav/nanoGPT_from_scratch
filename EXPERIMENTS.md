# Experiments

### Phase 1 : Baseline Bigram without model training

- batch_size : 32
- block_size : 8
- embedding table : 65 * 65
- loss_observed : 4.7974

### Phase 2 : Baseline Bigram model with training

- batch_size : 32
- block_size : 8
- embedding table : 65 * 65
- parameters = 4225
- learning_rate = 1e-2
- iterations = 5000
- training_loss : 2.4570
- validation_loss : 2.4664
- example text generated : 

        "CExthy brid owindakis by bth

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
        MPOLI s, d mothak"

### Phase 3 : Bigram model with single attention head

- batch_size : 32
- block_size : 8
- n_embed : 32
- head_size : 32
- token_embedding table : 65 * 32
- position_embedding table : 8 * 32
- parameters = 7553
- learning_rate = 1e-3
- iterations = 10000
- training_loss : 2.3596
- validation_loss : 2.3771
- example text generated : 

        "Whe thik bry cowi,
        TAOLOLEOROKE NIGLO:
        Bay doe.
        S:
        O-'ts mealilanss:
        Want he uwear, vet?
        F dilas ate awice my.
        
        Hastaru zorou knowns, tof is heile mil; dill, bes iree sen cie lat Heridrovets, and Win ngarigoerabous lllind meal.
        -hul, onchiry ptupr aiss hew ye wllin's normopeeelaves
        Momy yu, dlilthak
        "

### Phase 4 : Bigram model with Multi attention head

- batch_size : 32
- block_size : 8
- n_embed : 32
- n_head : 4
- head_size : 32 // 4 = 8
- token_embedding table : 65 * 32
- position_embedding table : 8 * 32
- parameters = 7553
- learning_rate = 1e-3
- iterations = 10000
- training_loss : 2.1767
- validation_loss : 2.2208
- example text generated : 

        "Whe they bridcowd,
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
        "

### Phase 5 : GPT model (`0.8M)
-Decoder_blocks : 4
- batch_size : 32
- block_size : 64
- n_embed : 128
- n_head : 4
- head_size : 128 // 4 = 32
- token_embedding table : 65 * 128
- position_embedding table : 64 * 128
- parameters = 816705
- learning_rate = 1e-4
- iterations = 10000
- dropout : 0.1
- training_loss : 1.6551
- validation_loss : 1.7917
- example text generated : 

            " 
                Joost But wo there it grome comfe,' their bonw timemphice
                Tears thus lord; bened to comedicious for charings to,
                We this brick too frong himself.
          
                QUEEN SIO:
                So I thou for cave wish my mean rut not some: ever of fol
                Porguite and stand and all
                For one to sing's: 'tis and flangel of their with annow
                T
            "
### Phase 6 : GPT model Scaled (~10M)
- Decoder_blocks : 6
- batch_size : 32
- block_size : 256
- n_embed : 384
- n_head : 6
- head_size : 384 // 6 = 64
- token_embedding table : 65 * 384
- position_embedding table : 256 * 384
- parameters = 10788929 (~10M)
- learning_rate = 1e-4
- iterations = 10000
- dropout : 0.2
- training_loss : 1.2611
- validation_loss : 1.5143
- time_for_training : ~36 min
- example text generated : 

            " 
                We have we would bed,
                Here you on my iwn the firm of presently blanchs;
                But thou art the king to die the power thy king,
                And sea kill upon thy high friend love actard:
                Ome, what one at then?
                
                SICINIUS:
                No, sir, you may a
                Brid till I did all and with goodly half to hell,
                Tell the world wicking spirit
            "
### Phase 7 : GPT model Scaled (~10M) + 5000 More iterations + weight tying + bias = False
- Decoder_blocks : 6
- batch_size : 32
- block_size : 256
- n_embed : 384
- n_head : 6
- head_size : 384 // 6 = 64
- token_embedding table : 65 * 384
- position_embedding table : 256 * 384
- parameters = 10745088 (~10M)
- learning_rate = 1e-4
- iterations = 15000
- dropout : 0.2
- training_loss : 1.2429
- validation_loss : 1.5083
- time_for_training : ~58 min (115 s / 500 iters)
- example text generated : 
  - prompt given : "KING"

            " 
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
            "
### Phase 8 : GPT model Scaled (~10M) + above model + learning rate decay + Mixed precision training + scaled dot product attention + Inference parameters
- Decoder_blocks : 6
- batch_size : 32
- block_size : 256
- n_embed : 384
- n_head : 6
- head_size : 384 // 6 = 64
- token_embedding table : 65 * 384
- position_embedding table : 256 * 384
- parameters = 10745088 (~10M)
- max_learning_rate = 6e-4
- min_learning_rate = 6e-5
- warmup_iterations = 200
- total_iterations = 7000
- dropout : 0.2
- training_loss : 1.1592
- validation_loss : 1.4873
- time_for_training : ~10min (40 s / 500 iters)
- example text generated : 
  - temperature : 0.9
  - top_k : 20
  - prompt given : "KING"

            " 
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
            "