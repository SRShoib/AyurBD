# Gate and open-set test images (planned, nothing downloaded by this step)

| set | split | source | classes or taxa | images |
|---|---|---|---|---|
| non-plant: animals | dev | Open Images, CC BY 2.0 | Horse | up to 6 |
| non-plant: vehicles | dev | Open Images, CC BY 2.0 | Bicycle | up to 6 |
| non-plant: objects | dev | Open Images, CC BY 2.0 | Clock, Couch, Mobile phone | up to 18 |
| non-plant: people | dev | Open Images, CC BY 2.0 | Human face, Girl, Baby | up to 15 |
| non-plant: documents | dev | Open Images, CC BY 2.0 | Document, Handwriting, Receipt | up to 15 |
| non-plant: drawings | dev | Open Images, CC BY 2.0 | Drawing, Cartoon, Sketch | up to 18 |
| non-plant: xray | dev | Open Images, CC BY 2.0 | X-ray, Radiography, Medical radiography, Medical imaging | up to 40 |
| non-plant: animals2 | dev | Open Images, CC BY 2.0 | Cattle, Fish, Elephant, Monkey, Insect, Rabbit | up to 36 |
| non-plant: vehicles2 | dev | Open Images, CC BY 2.0 | Motorcycle, Boat, Airplane, Train | up to 24 |
| non-plant: rooms | dev | Open Images, CC BY 2.0 | Window, Door, Kitchen, Bathroom | up to 24 |
| non-plant: food | dev | Open Images, CC BY 2.0 | Pizza, Hamburger, Drink, Coffee cup, Cookie | up to 30 |
| non-plant: objects2 | dev | Open Images, CC BY 2.0 | Tool, Clothing, Telephone, Television, Camera, Glasses, Backpack, Watch | up to 48 |
| non-plant: people2 | dev | Open Images, CC BY 2.0 | Boy, Human hand, Human head | up to 18 |
| non-plant: documents2 | dev | Open Images, CC BY 2.0 | Map, Diagram, Label, Logo, Font, Newspaper, Magazine | up to 42 |
| non-plant: drawings2 | dev | Open Images, CC BY 2.0 | Anime, Comics, Animation, Sculpture | up to 24 |
| plant candidates | dev | iNaturalist, cc0, cc-by | Acer platanoides, Liriodendron tulipifera, Lupinus polyphyllus, Hydrangea macrophylla, Tulipa gesneriana, Betula pendula | up to 72 |
| non-plant: people | test | Open Images, CC BY 2.0 | Man, Woman, Selfie | up to 21 |
| non-plant: animals | test | Open Images, CC BY 2.0 | Dog, Cat, Bird | up to 21 |
| non-plant: vehicles | test | Open Images, CC BY 2.0 | Car, Bus, Truck | up to 21 |
| non-plant: rooms | test | Open Images, CC BY 2.0 | Building, Chair, Table, Bed | up to 20 |
| non-plant: food | test | Open Images, CC BY 2.0 | Food, Cake, Bread | up to 21 |
| non-plant: objects | test | Open Images, CC BY 2.0 | Bottle, Footwear, Toy, Laptop, Computer monitor | up to 20 |
| non-plant: documents | test | Open Images, CC BY 2.0 | Screenshot, Text, Book, Poster, Menu | up to 20 |
| non-plant: drawings | test | Open Images, CC BY 2.0 | Illustration, Painting, Mural, Graffiti | up to 20 |
| plant candidates | test | iNaturalist, cc0, cc-by | Fagus sylvatica, Carpinus betulus, Platanus occidentalis, Tilia cordata, Monstera deliciosa, Philodendron hederaceum, Liquidambar styraciflua, Nyssa sylvatica, Bellis perennis, Fuchsia magellanica, Forsythia suspensa, Cercis canadensis, Alnus glutinosa | up to 208 |
| gate leaf positives (natural background) | dev | iNaturalist, cc0, cc-by | 40 taxa | up to 400 candidates |
| non-plant: xray | test | Wikimedia Commons, CC0, public domain, CC BY | chest, head, hand, wrist, knee, foot, pelvis, shoulder, dental, abdomen, neck, ct, mri, ultrasound | up to 56 candidates |
| non-plant: xray | dev | Wikimedia Commons, CC0, public domain, CC BY | torso, lower_limb, upper_limb, children, elbow, ankle, ct_abdomen, ct_temporal, fmri, doppler, ultrasound_exam | up to 44 candidates |

Targets after review: {'dev': {'non_plant': 90, 'whole_plant': 30, 'xray': 10}, 'test': {'non_plant': 180, 'leaf': 50, 'whole_plant': 50}}

Files go to `data/raw/gate_eval/<split>/<set>/`; the manifest is `ml/configs/gate_eval_manifest.csv`.
