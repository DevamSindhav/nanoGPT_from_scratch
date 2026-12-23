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