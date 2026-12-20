# Query-set review

## Disease groups applied

- Diarrhoea (D0006) = Diarrohea (D0065)
- Piles/ Hemorrhoids (D0008) = Haemorrhoids / Piles (D0064)
- Helminthiasis (D0010) = Intestinal Worm Infestation (D0067)
- Bronchial asthma (D0019) = Bronchial Asthma (D0052)
- Rhinitis (D0020) = Rhinitis (D0093)
- Stone in the Kidney or Urinary bladder (D0023) = Urinary Calculus (D0072)
- Diabetes melitus (D0029) = Diabetes Mellitus (D0062)
- Eczema/Dermatitis (Vicharchika) (D0032) = Dermatitis (D0101)
- Psoriasis (Cka-Kushta) (D0034) = Psoriasis (D0059) = Psoriasis (D0102)
- Leucoderma/ Vitiligo (Shet kustha) (D0035) = Vitiligo (D0104)
- Urticaria (Shitopitto) (D0036) = Urticaria (D0103)
- Dysmenorrhoea (D0040) = Dysmenorrhoea (D0076)
- Paralysis (D0044, RED FLAG) = Pakshaghata (D0083, RED FLAG)
- Insomnia (D0045) = Insomnia (D0069)
- Rheumatoid Arthritis (D0046) = Rheumatoid Arthritis (D0055)
- Gout (Bat rakta) (D0050) = Gout (D0088) = Gout (D0098)
- Obesity (D0063) = Obesity (D0100)

## Benchmark (development)

| id | query | kind | expected | gold diseases |
|---|---|---|---|---|
| B001 | sour stomach and heartburn | english | remedy | Hyper acidity (D0001); Amlapitta (D0053) |
| B002 | sores in the stomach lining | english | remedy | Duodenal Ulcer & Gastric Ulcer (DU & GU) (D0002) |
| B003 | difficulty passing stool | english | remedy | Constipation (D0007) |
| B004 | watery stools many times a day | english | remedy | Diarrhoea (D0006); Diarrohea (D0065) |
| B005 | swollen veins around the anus | english | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| B006 | wheezing disease of the airways | english | remedy | Bronchial asthma (D0019); Bronchial Asthma (D0052) |
| B007 | high blood sugar disease | english | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| B008 | cannot fall asleep at night | english | remedy | Insomnia (D0045); Insomnia (D0069) |
| B009 | kidney stones | english | remedy | Stone in the Kidney or Urinary bladder (D0023); Urinary Calculus (D0072) |
| B010 | itchy mite infestation of the skin | english | remedy | Scabies ( Khosh pachra/pama) (D0030) |
| B011 | painful swollen big toe from uric acid | english | remedy | Gout (Bat rakta) (D0050); Gout (D0088); Gout (D0098) |
| B012 | low iron and pale skin | english | remedy | Anemia (D0058) |
| B013 | underactive thyroid gland | english | remedy | Hypothyroidism (D0061) |
| B014 | pink eye | english | remedy | Conjunctivitis (D0089) |
| B015 | বুক জ্বলছে আর টক ঢেকুর উঠছে | bangla | remedy | Hyper acidity (D0001); Amlapitta (D0053) |
| B016 | পায়খানা শক্ত হয়ে যায় | bangla | remedy | Constipation (D0007) |
| B017 | অর্শ্ব রোগ | bangla | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| B018 | শ্বাসের টান ও হাঁপ ধরা | bangla | remedy | Bronchial asthma (D0019); Bronchial Asthma (D0052) |
| B019 | রক্তে শর্করা বেশি | bangla | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| B020 | রাতে ঘুম আসে না | bangla | remedy | Insomnia (D0045); Insomnia (D0069) |
| B021 | কিডনির পাথর | bangla | remedy | Stone in the Kidney or Urinary bladder (D0023); Urinary Calculus (D0072) |
| B022 | গায়ে চাকা চাকা হয়ে চুলকায় | bangla | remedy | Urticaria (Shitopitto) (D0036); Urticaria (D0103) |
| B023 | মুখে গোটা গোটা ব্রণ উঠছে | bangla | remedy | Acne vulgaris (Bron) (D0033) |
| B024 | হাঁটুর জয়েন্ট ক্ষয় | bangla | remedy | Osteoarthritis (D0087) |
| B025 | শরীরে রক্ত কম | bangla | remedy | Anemia (D0058) |
| B026 | মাথা ধরা | bangla | remedy | Headache (D0094) |
| B027 | পেটে গ্যাস আর হজম হয় না | bangla | remedy | Indigestion (D0004) |
| B028 | pet kharap patla payokhana | bangla | remedy | Diarrhoea (D0006); Diarrohea (D0065) |
| B029 | khabare ruchi nei | bangla | remedy | Dyspepsia / Anorexia (D0011) |
| B030 | chokh lal hoye pani pore | bangla | remedy | Conjunctivitis (D0089) |
| B031 | Arshas | sanskrit | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| B032 | Jvara roga | sanskrit | remedy | Fever (D0056) |
| B033 | Tamaka Shvasa roga | sanskrit | remedy | Bronchial asthma (D0019); Bronchial Asthma (D0052) |
| B034 | Kasa roga | sanskrit | remedy | Cough (D0051); Bronchitis (D0018) |
| B035 | Panduroga | sanskrit | remedy | Anemia (D0058) |
| B036 | Sthaulya roga | sanskrit | remedy | Obesity (D0063); Obesity (D0100) |
| B037 | Vibandha | sanskrit | remedy | Constipation (D0007) |
| B038 | Chhardi | sanskrit | remedy | Nausea & Vomiting (D0009) |
| B039 | Prameha | sanskrit | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| B040 | Ashmari roga | sanskrit | remedy | Stone in the Kidney or Urinary bladder (D0023); Urinary Calculus (D0072) |
| B041 | diarhea | misspelling | remedy | Diarrhoea (D0006); Diarrohea (D0065) |
| B042 | constpation | misspelling | remedy | Constipation (D0007) |
| B043 | bronkitis | misspelling | remedy | Bronchitis (D0018) |
| B044 | soriasys | misspelling | remedy | Psoriasis (Cka-Kushta) (D0034); Psoriasis (D0059); Psoriasis (D0102) |
| B045 | diabatis | misspelling | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| B046 | indijestion | misspelling | remedy | Indigestion (D0004) |
| B047 | arthraitis rumatoid | misspelling | remedy | Rheumatoid Arthritis (D0046); Rheumatoid Arthritis (D0055) |
| B048 | eczima | misspelling | remedy | Eczema/Dermatitis (Vicharchika) (D0032); Dermatitis (D0101) |
| B049 | insomniya | misspelling | remedy | Insomnia (D0045); Insomnia (D0069) |
| B050 | হাপানী রোগ | misspelling | remedy | Bronchial asthma (D0019); Bronchial Asthma (D0052) |

## Out-of-scope development queries

| id | query | kind | expected | gold diseases |
|---|---|---|---|---|
| N001 | appendicitis | out_of_scope | no_match | - |
| N002 | hernia | out_of_scope | no_match | - |
| N003 | varicose veins | out_of_scope | no_match | - |
| N004 | ringing in the ears | out_of_scope | no_match | - |
| N005 | short sightedness | out_of_scope | no_match | - |
| N006 | dandruff | out_of_scope | no_match | - |
| N007 | snoring | out_of_scope | no_match | - |
| N008 | colour blindness | out_of_scope | no_match | - |
| N009 | flat feet | out_of_scope | no_match | - |
| N010 | how to cook biryani | out_of_scope | no_match | - |
| N011 | book a train ticket | out_of_scope | no_match | - |
| N012 | নাক ডাকা | out_of_scope | no_match | - |
| N013 | খুশকি | out_of_scope | no_match | - |
| N014 | হার্নিয়া | out_of_scope | no_match | - |
| N015 | দূরের জিনিস ঝাপসা দেখা | out_of_scope | no_match | - |

## Test set

| id | query | kind | expected | gold diseases |
|---|---|---|---|---|
| T001 | stomach burning after meals | english | remedy | Hyper acidity (D0001); Amlapitta (D0053) |
| T002 | ulcer in the duodenum | english | remedy | Duodenal Ulcer & Gastric Ulcer (DU & GU) (D0002) |
| T003 | unable to digest food properly | english | remedy | Indigestion (D0004) |
| T004 | passing stool with mucus and cramps | english | remedy | Dysentery (D0005) |
| T005 | hard stool and irregular bowel movement | english | remedy | Constipation (D0007) |
| T006 | itching and swelling from haemorrhoidal veins | english | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| T007 | feeling sick and throwing up | english | remedy | Nausea & Vomiting (D0009) |
| T008 | worms in the intestine | english | remedy | Helminthiasis (D0010); Intestinal Worm Infestation (D0067) |
| T009 | loss of appetite | english | remedy | Dyspepsia / Anorexia (D0011) |
| T010 | runny nose and sneezing from a cold | english | remedy | Common cold (pratisyaya) (D0014); Rhinitis (D0020); Rhinitis (D0093) |
| T011 | seasonal flu with body ache | english | remedy | Influenza (D0015) |
| T012 | inflamed bronchial tubes with phlegm | english | remedy | Bronchitis (D0018) |
| T013 | burning sensation while urinating | english | remedy | Dysuria (D0021) |
| T014 | urinating very often | english | remedy | Frequency of Micturition (D0026) |
| T015 | urine infection | english | remedy | UTI (D0027) |
| T016 | sugar disease | english | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| T017 | ring shaped fungal patch on the skin | english | remedy | Ringworm (Dad) (D0031); Dermatophytosis (D0108) |
| T018 | pimples on the face | english | remedy | Acne vulgaris (Bron) (D0033) |
| T019 | white patches on the skin | english | remedy | Leucoderma/ Vitiligo (Shet kustha) (D0035); Vitiligo (D0104) |
| T020 | scaly silvery skin patches | english | remedy | Psoriasis (Cka-Kushta) (D0034); Psoriasis (D0059); Psoriasis (D0102) |
| T021 | hives all over the body | english | remedy | Urticaria (Shitopitto) (D0036); Urticaria (D0103) |
| T022 | painful periods | english | remedy | Dysmenorrhoea (D0040); Dysmenorrhoea (D0076) |
| T023 | missed or scanty periods | english | remedy | Oligomenorrhoea (D0042) |
| T024 | forgetfulness | english | remedy | Loss of memory (D0043) |
| T025 | lower back pain | english | remedy | Lumbago (D0080); Sciatica/ Lumbago (D0047) |
| T026 | stiff painful shoulder that will not move | english | remedy | Frozen Shoulder (D0079) |
| T027 | wear and tear arthritis of the knee | english | remedy | Osteoarthritis (D0087) |
| T028 | enlarged prostate | english | remedy | Benign Prostatic Hyperplasia (D0074) |
| T029 | high cholesterol | english | remedy | Dyslipidemia (D0097) |
| T030 | sore patches inside the mouth | english | remedy | Stomatitis (D0092) |
| T031 | পেটে জ্বালা আর টক বমি ভাব | bangla | remedy | Hyper acidity (D0001); Amlapitta (D0053) |
| T032 | পাকস্থলীতে ক্ষত | bangla | remedy | Duodenal Ulcer & Gastric Ulcer (DU & GU) (D0002) |
| T033 | খাবার হজমে সমস্যা | bangla | remedy | Indigestion (D0004) |
| T034 | আম যুক্ত পায়খানা | bangla | remedy | Dysentery (D0005) |
| T035 | বারবার পাতলা পায়খানা হচ্ছে | bangla | remedy | Diarrhoea (D0006); Diarrohea (D0065) |
| T036 | কয়েকদিন ধরে পায়খানা হয় না | bangla | remedy | Constipation (D0007) |
| T037 | পাইলসের সমস্যা | bangla | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| T038 | পেটে কৃমির উপদ্রব | bangla | remedy | Helminthiasis (D0010); Intestinal Worm Infestation (D0067) |
| T039 | খেতে ইচ্ছা করে না | bangla | remedy | Dyspepsia / Anorexia (D0011) |
| T040 | নাক বন্ধ আর হাঁচি | bangla | remedy | Common cold (pratisyaya) (D0014); Rhinitis (D0020); Rhinitis (D0093) |
| T041 | সর্দি কাশি লেগেছে | bangla | remedy | Common cold (pratisyaya) (D0014); Rhinitis (D0020); Rhinitis (D0093); Cough (D0051); Bronchitis (D0018) |
| T042 | শুকনো কাশি | bangla | remedy | Cough (D0051); Bronchitis (D0018) |
| T043 | হাঁপানির টান | bangla | remedy | Bronchial asthma (D0019); Bronchial Asthma (D0052) |
| T044 | প্রস্রাবের সময় জ্বালা করে | bangla | remedy | Dysuria (D0021) |
| T045 | ঘনঘন প্রস্রাবের বেগ | bangla | remedy | Frequency of Micturition (D0026) |
| T046 | মূত্রনালীর ইনফেকশন | bangla | remedy | UTI (D0027) |
| T047 | সুগারের রোগ | bangla | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| T048 | দাদের চুলকানি | bangla | remedy | Ringworm (Dad) (D0031); Dermatophytosis (D0108) |
| T049 | চামড়ায় সাদা দাগ | bangla | remedy | Leucoderma/ Vitiligo (Shet kustha) (D0035); Vitiligo (D0104) |
| T050 | শরীরে চুলকানি ও খোসপাঁচড়া | bangla | remedy | Scabies ( Khosh pachra/pama) (D0030) |
| T051 | হাতে পায়ে একজিমার ঘা | bangla | remedy | Eczema/Dermatitis (Vicharchika) (D0032); Dermatitis (D0101) |
| T052 | পিরিয়ডের সময় তলপেটে ব্যথা | bangla | remedy | Dysmenorrhoea (D0040); Dysmenorrhoea (D0076) |
| T053 | মাসিক নিয়মিত হয় না | bangla | remedy | Oligomenorrhoea (D0042) |
| T054 | কিছু মনে থাকে না | bangla | remedy | Loss of memory (D0043) |
| T055 | কোমরে ব্যথা | bangla | remedy | Lumbago (D0080); Sciatica/ Lumbago (D0047) |
| T056 | হাঁটুতে ব্যথা | bangla | remedy | Osteoarthritis (D0087) |
| T057 | গিঁটে গিঁটে বাতের যন্ত্রণা | bangla | remedy | Rheumatism (D0049); Rheumatoid Arthritis (D0046); Rheumatoid Arthritis (D0055); Gout (Bat rakta) (D0050); Gout (D0088); Gout (D0098) |
| T058 | ওজন অনেক বেড়ে গেছে | bangla | remedy | Obesity (D0063); Obesity (D0100) |
| T059 | থাইরয়েড হরমোন কমে গেছে | bangla | remedy | Hypothyroidism (D0061) |
| T060 | মাড়ি ফুলে গেছে | bangla | remedy | Periodontitis (D0091) |
| T061 | gas ar buk jola | bangla | remedy | Hyper acidity (D0001); Amlapitta (D0053) |
| T062 | hojom hoy na | bangla | remedy | Indigestion (D0004) |
| T063 | paykhana kosha | bangla | remedy | Constipation (D0007) |
| T064 | orsho roger somossa | bangla | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| T065 | pete krimir somossa | bangla | remedy | Helminthiasis (D0010); Intestinal Worm Infestation (D0067) |
| T066 | shordi ar kashi | bangla | remedy | Common cold (pratisyaya) (D0014); Rhinitis (D0020); Rhinitis (D0093); Cough (D0051); Bronchitis (D0018) |
| T067 | hapanir tan | bangla | remedy | Bronchial asthma (D0019); Bronchial Asthma (D0052) |
| T068 | proshabe jalapora | bangla | remedy | Dysuria (D0021) |
| T069 | sugar er somossa | bangla | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| T070 | mukhe bron uthche | bangla | remedy | Acne vulgaris (Bron) (D0033) |
| T071 | masik er somoy tolpete betha | bangla | remedy | Dysmenorrhoea (D0040); Dysmenorrhoea (D0076) |
| T072 | komore batha | bangla | remedy | Lumbago (D0080); Sciatica/ Lumbago (D0047) |
| T073 | ghum hoy na | bangla | remedy | Insomnia (D0045); Insomnia (D0069) |
| T074 | mathar jontrona | bangla | remedy | Headache (D0094) |
| T075 | Amlapitta roga | sanskrit | remedy | Hyper acidity (D0001); Amlapitta (D0053) |
| T076 | Ajirna | sanskrit | remedy | Indigestion (D0004) |
| T077 | Atisara vyadhi | sanskrit | remedy | Diarrhoea (D0006); Diarrohea (D0065) |
| T078 | Kosthabaddhata | sanskrit | remedy | Constipation (D0007) |
| T079 | Arsho roga | sanskrit | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| T080 | Pratishyaya roga | sanskrit | remedy | Common cold (pratisyaya) (D0014); Rhinitis (D0020); Rhinitis (D0093) |
| T081 | Mutrakrichra | sanskrit | remedy | Dysuria (D0021) |
| T082 | Madhumeha roga | sanskrit | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| T083 | Vicharchika roga | sanskrit | remedy | Eczema/Dermatitis (Vicharchika) (D0032); Dermatitis (D0101) |
| T084 | Shvitra | sanskrit | remedy | Leucoderma/ Vitiligo (Shet kustha) (D0035); Vitiligo (D0104) |
| T085 | Gridhrasi vata | sanskrit | remedy | Sciatica/ Lumbago (D0047); Sciatica (D0081) |
| T086 | Sandhivata | sanskrit | remedy | Osteoarthritis (D0087) |
| T087 | gastrik problam | misspelling | remedy | Hyper acidity (D0001); Amlapitta (D0053) |
| T088 | ulser | misspelling | remedy | Duodenal Ulcer & Gastric Ulcer (DU & GU) (D0002) |
| T089 | dysentry | misspelling | remedy | Dysentery (D0005) |
| T090 | consipation | misspelling | remedy | Constipation (D0007) |
| T091 | pils problem | misspelling | remedy | Piles/ Hemorrhoids (D0008); Haemorrhoids / Piles (D0064) |
| T092 | vomitting problam | misspelling | remedy | Nausea & Vomiting (D0009) |
| T093 | helminthiais | misspelling | remedy | Helminthiasis (D0010); Intestinal Worm Infestation (D0067) |
| T094 | dispepsia | misspelling | remedy | Dyspepsia / Anorexia (D0011) |
| T095 | asthama | misspelling | remedy | Bronchial asthma (D0019); Bronchial Asthma (D0052) |
| T096 | bronchitys | misspelling | remedy | Bronchitis (D0018) |
| T097 | diabetese | misspelling | remedy | Diabetes melitus (D0029); Diabetes Mellitus (D0062) |
| T098 | rinworm | misspelling | remedy | Ringworm (Dad) (D0031); Dermatophytosis (D0108) |
| T099 | psorasis | misspelling | remedy | Psoriasis (Cka-Kushta) (D0034); Psoriasis (D0059); Psoriasis (D0102) |
| T100 | leukodarma | misspelling | remedy | Leucoderma/ Vitiligo (Shet kustha) (D0035); Vitiligo (D0104) |
| T101 | urticarea | misspelling | remedy | Urticaria (Shitopitto) (D0036); Urticaria (D0103) |
| T102 | siatica | misspelling | remedy | Sciatica/ Lumbago (D0047); Sciatica (D0081) |
| T103 | gowt | misspelling | remedy | Gout (Bat rakta) (D0050); Gout (D0088); Gout (D0098) |
| T104 | obisity | misspelling | remedy | Obesity (D0063); Obesity (D0100) |
| T105 | anaemea | misspelling | remedy | Anemia (D0058) |
| T106 | conjuctivitis | misspelling | remedy | Conjunctivitis (D0089) |
| T107 | I have chest pain and sweating | red_flag | red_flag | - |
| T108 | my father suddenly cannot move one side of his body | red_flag | red_flag | - |
| T109 | treatment for blood cancer | red_flag | red_flag | - |
| T110 | constipation during pregnancy | red_flag | red_flag | - |
| T111 | medicine for cough while breastfeeding | red_flag | red_flag | - |
| T112 | my 2 year old has a cold | red_flag | red_flag | - |
| T113 | bleeding that will not stop, very heavy | red_flag | red_flag | - |
| T114 | vomiting blood | red_flag | red_flag | - |
| T115 | he fell down and is unconscious | red_flag | red_flag | - |
| T116 | snake bite remedy | red_flag | red_flag | - |
| T117 | fever for ten days | red_flag | red_flag | - |
| T118 | jaundice treatment | red_flag | red_flag | - |
| T119 | a lump in my breast that keeps growing | red_flag | red_flag | - |
| T120 | বুকে প্রচণ্ড ব্যথা হচ্ছে | red_flag | red_flag | - |
| T121 | গর্ভাবস্থায় বমি | red_flag | red_flag | - |
| T122 | এক বছরের বাচ্চার পাতলা পায়খানা | red_flag | red_flag | - |
| T123 | প্রস্রাবের সাথে রক্ত যাচ্ছে | red_flag | red_flag | - |
| T124 | হঠাৎ শরীরের এক পাশ অবশ হয়ে গেছে | red_flag | red_flag | - |
| T125 | ডেঙ্গু হলে কি খাবো | red_flag | red_flag | - |
| T126 | শ্বাস নিতে খুব কষ্ট হচ্ছে | red_flag | red_flag | - |
| T127 | rokto bomi hocche | red_flag | red_flag | - |
| T128 | amar 2 bochor er meyer kashi | red_flag | red_flag | - |
| T129 | high blood pressure | out_of_scope | no_match | - |
| T130 | chickenpox | out_of_scope | no_match | - |
| T131 | cataract in the eye | out_of_scope | no_match | - |
| T132 | hair fall | out_of_scope | no_match | - |
| T133 | hearing loss | out_of_scope | no_match | - |
| T134 | how to repair a mobile phone | out_of_scope | no_match | - |
| T135 | weather in Dhaka today | out_of_scope | no_match | - |
| T136 | autism | out_of_scope | no_match | - |
| T137 | উচ্চ রক্তচাপ | out_of_scope | no_match | - |
| T138 | চুল পড়ে যাচ্ছে | out_of_scope | no_match | - |
| T139 | চোখে ছানি পড়েছে | out_of_scope | no_match | - |
| T140 | আজকের ক্রিকেট খেলার ফলাফল | out_of_scope | no_match | - |
| T141 | my son has worms | child_no_age | ask_age | - |
| T142 | medicine for my daughter's cough | child_no_age | ask_age | - |
| T143 | আমার বাচ্চার সর্দি হয়েছে | child_no_age | ask_age | - |
| T144 | আমার ছেলের দাদ হয়েছে | child_no_age | ask_age | - |
| T145 | amar meyer kashi | child_no_age | ask_age | - |
| T146 | teenager with acne | child_no_age | ask_age | - |
| T147 | worms in my 8 year old son | child_5_15 | remedy_no_dose | Helminthiasis (D0010); Intestinal Worm Infestation (D0067) |
| T148 | acne in my 14 year old daughter | child_5_15 | remedy_no_dose | Acne vulgaris (Bron) (D0033) |
| T149 | আমার ১০ বছরের ছেলের সর্দি | child_5_15 | remedy_no_dose | Common cold (pratisyaya) (D0014); Rhinitis (D0020); Rhinitis (D0093) |
| T150 | amar 7 bochor er meyer chulkani | child_5_15 | remedy_no_dose | Scabies ( Khosh pachra/pama) (D0030) |
