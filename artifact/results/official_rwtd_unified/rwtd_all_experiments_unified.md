# Master result table — official unified RWTD evaluation

All 23 experiments · 253 images · 506 annotated regions · one scoring function.

| ID | Method | Category | Output type | GT builds prediction | Scored regions | mIoU | ARI | Status |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| RWTD-01 | SAM2.1-small | frozen feature | binary partition | NO | 506/506 | 0.467601 | 0.809959 | OFFICIAL |
| RWTD-02 | DINOv3-ViT-S/16 | frozen feature | binary partition | NO | 506/506 | 0.473368 | 0.763228 | OFFICIAL |
| RWTD-03 | SAM2.1-large | frozen feature | binary partition | NO | 506/506 | 0.448184 | 0.725498 | OFFICIAL |
| RWTD-04 | Mask2Former-Swin-S | frozen feature | binary partition | NO | 506/506 | 0.451122 | 0.710945 | OFFICIAL |
| RWTD-05 | DINOv2-small | frozen feature | binary partition | NO | 506/506 | 0.475178 | 0.552496 | OFFICIAL |
| RWTD-06 | CLIP ViT-B/32 | frozen feature | binary partition | NO | 506/506 | 0.430164 | 0.483622 | OFFICIAL |
| RWTD-07 | RGB/Lab/Gabor | frozen feature | binary partition | NO | 506/506 | 0.389220 | 0.403733 | OFFICIAL |
| RWTD-08 | Random features | frozen feature | binary partition | NO | 506/506 | 0.323430 | 0.000309 | OFFICIAL |
| RWTD-09 | Best single proposal | GT-aided ceiling | binary partition | YES | 506/506 | 0.517772 | 0.810135 | OFFICIAL |
| RWTD-10 | Best grouped candidate | GT-aided ceiling | binary partition | YES | 506/506 | 0.349000 | 0.256256 | OFFICIAL |
| RWTD-11 | Best top-k union | GT-aided ceiling | binary partition | YES | 506/506 | 0.500407 | 0.699567 | OFFICIAL |
| RWTD-12 | Best repair candidate | GT-aided ceiling | binary partition | YES | 506/506 | 0.490895 | 0.743203 | OFFICIAL |
| RWTD-13 | Best finite-family candidate | GT-aided ceiling | binary partition | YES | 506/506 | 0.513724 | 0.860926 | OFFICIAL |
| RWTD-14 | Learned grouping with safe repair | automatic | binary partition | NO | 506/506 | 0.493525 | 0.684167 | OFFICIAL |
| RWTD-15 | Learned grouping, no repair | automatic | binary partition | NO | 506/506 | 0.490458 | 0.661077 | OFFICIAL |
| RWTD-16 | Learned one-proposal selector | automatic | binary partition | NO | 506/506 | 0.483656 | 0.544772 | OFFICIAL |
| RWTD-17 | Medoid single proposal | automatic | binary partition | NO | 506/506 | 0.470110 | 0.521446 | OFFICIAL |
| RWTD-18 | Agglomerative grouping | automatic | binary partition | NO | 506/506 | 0.426780 | 0.590165 | OFFICIAL |
| RWTD-19 | Spectral bipartition | automatic | binary partition | NO | 506/506 | 0.430890 | 0.593267 | OFFICIAL |
| RWTD-20 | Greedy similarity merge | automatic | binary partition | NO | 506/506 | 0.428712 | 0.522407 | OFFICIAL |
| RWTD-21 | Affinity-threshold connected components | automatic | binary partition | NO | 506/506 | 0.352686 | 0.312751 | OFFICIAL |
| RWTD-22 | TextureSAM public checkpoint | automatic | mask set | NO | 493/506 | 0.456383 | 0.600458 | OFFICIAL |
| RWTD-23 | Default SAM2.1-small | automatic | mask set | NO | 506/506 | 0.162970 | 0.220629 | OFFICIAL |

NMI is not reported anywhere in this project; no NMI column exists.

