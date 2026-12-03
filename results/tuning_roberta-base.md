# Hyperparameter tuning (roberta-base)

Every configuration is trained once; the one with the best **dev** score is selected (bold), and only its test score is reported in the paper. Test scores of the other points are shown for transparency.


## atsc_laptops

| config | dev | test | best epoch |
|---|---|---|---|
| **pooling=span, lr=3e-05** | 80.0 | 75.2 | 3 |
| pooling=cls, lr=2e-05 | 79.3 | 78.7 | 2 |
| pooling=cls, lr=3e-05 | 78.8 | 77.4 | 5 |
| pooling=span, lr=2e-05 | 78.0 | 79.3 | 3 |
| pooling=cls, lr=1e-05 | 77.7 | 74.1 | 4 |
| pooling=span, lr=1e-05 | 75.2 | 78.9 | 2 |

## atsc_restaurants

| config | dev | test | best epoch |
|---|---|---|---|
| **pooling=span, lr=2e-05** | 77.4 | 81.1 | 4 |
| pooling=span, lr=1e-05 | 77.1 | 78.2 | 5 |
| pooling=cls, lr=3e-05 | 76.4 | 79.7 | 5 |
| pooling=cls, lr=2e-05 | 76.4 | 80.6 | 5 |
| pooling=span, lr=3e-05 | 76.1 | 80.2 | 5 |
| pooling=cls, lr=1e-05 | 74.4 | 77.7 | 5 |

## ate_laptops

| config | dev | test | best epoch |
|---|---|---|---|
| **lr=3e-05** | 84.8 | 87.1 | 5 |
| lr=5e-05 | 84.0 | 86.7 | 5 |
| lr=2e-05 | 82.4 | 83.7 | 2 |

## ate_restaurants

| config | dev | test | best epoch |
|---|---|---|---|
| **lr=3e-05** | 89.4 | 90.8 | 4 |
| lr=5e-05 | 88.8 | 90.5 | 4 |
| lr=2e-05 | 88.0 | 89.0 | 5 |

## joint_laptops

| config | dev | test | best epoch |
|---|---|---|---|
| **tag_loss_weight=0.7, epochs=8** | 68.6 | 68.6 | 7 |
| tag_loss_weight=0.5, epochs=8 | 66.4 | 68.0 | 6 |
| tag_loss_weight=0.3, epochs=8 | 65.5 | 68.2 | 8 |
| tag_loss_weight=0.7, epochs=5 | 63.5 | 66.1 | 4 |
| tag_loss_weight=0.5, epochs=5 | 58.7 | 64.2 | 5 |
| tag_loss_weight=0.3, epochs=5 | 56.7 | 60.4 | 5 |

## joint_restaurants

| config | dev | test | best epoch |
|---|---|---|---|
| **tag_loss_weight=0.7, epochs=8** | 72.3 | 76.6 | 7 |
| tag_loss_weight=0.5, epochs=8 | 72.1 | 76.7 | 6 |
| tag_loss_weight=0.7, epochs=5 | 72.1 | 76.5 | 5 |
| tag_loss_weight=0.3, epochs=8 | 70.9 | 77.0 | 8 |
| tag_loss_weight=0.5, epochs=5 | 70.7 | 74.2 | 5 |
| tag_loss_weight=0.3, epochs=5 | 66.1 | 72.0 | 5 |
