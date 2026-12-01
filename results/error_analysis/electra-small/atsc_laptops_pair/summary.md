# Error analysis: `electra-small\atsc_laptops_pair`

## Polarity errors: 155 of 638 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 49 | 31.6% |
| negation | 34 | 21.9% |
| mixed_polarity | 26 | 16.8% |
| contrast | 22 | 14.2% |
| comparative | 11 | 7.1% |
| implicit | 7 | 4.5% |
| unseen_aspect | 4 | 2.6% |
| other | 2 | 1.3% |

## Examples

### neutral_border
- *This laptop has only 2 USB ports, and they are both on the same side.*  
  aspect **USB ports**: gold negative, predicted neutral (0.72)
- *Cons: Screen resolution.*  
  aspect **Screen resolution**: gold negative, predicted neutral (0.89)
- *It's been time for a new laptop, and the only debate was which size of the Mac laptops, and whether to spring for the retina display.*  
  aspect **size**: gold neutral, predicted negative (0.98)

### negation
- *Did not enjoy the new Windows 8 and touchscreen functions.*  
  aspect **Windows 8**: gold negative, predicted positive (0.88)
- *No installation disk (DVD) is included.*  
  aspect **installation disk (DVD)**: gold neutral, predicted negative (0.99)
- *They don't just look good; they deliver excellent performance.*  
  aspect **look**: gold positive, predicted negative (0.57)

### mixed_polarity
- *From the speed to the multi touch gestures this operating system beats Windows easily.*  
  aspect **operating system**: gold positive, predicted negative (0.50)
- *From the speed to the multi touch gestures this operating system beats Windows easily.*  
  aspect **Windows**: gold negative, predicted positive (0.82)
- *I opted for the SquareTrade 3-Year Computer Accidental Protection Warranty ($1500-2000) which also support "accidents" like drops and spills that are NOT covered by AppleCare.*  
  aspect **SquareTrade 3-Year Computer Accidental Protection Warranty**: gold positive, predicted neutral (0.60)

### contrast
- *However, I can refute that OSX is "FAST".*  
  aspect **OSX**: gold negative, predicted positive (1.00)
- *Yes, that's a good thing, but it's made from aluminum that scratches easily.*  
  aspect **aluminum**: gold negative, predicted positive (0.86)
- *HOWEVER I chose two day shipping and it took over a week to arrive.*  
  aspect **shipping**: gold negative, predicted neutral (0.62)

### comparative
- *Other than not being a fan of click pads (industry standard these days) and the lousy internal speakers, it's hard for me to find things about this notebook I don't like, especially considering the $350 price tag.*  
  aspect **price tag**: gold positive, predicted negative (0.97)
- *On start up it asks endless questions just so itune can sell you more of their products.*  
  aspect **start up**: gold negative, predicted positive (0.99)
- *On start up it asks endless questions just so itune can sell you more of their products.*  
  aspect **itune**: gold negative, predicted positive (0.99)

### implicit
- *The baterry is very longer.*  
  aspect **baterry**: gold positive, predicted negative (0.96)
- *And the fact that Apple is driving the 13" RMBP with the Intel4000 graphic chip seems underpowered (to me.*  
  aspect **Intel4000 graphic chip**: gold negative, predicted positive (0.80)
- *Apple is unmatched in product quality,aesthetics,craftmanship, and customer service.*  
  aspect **craftmanship**: gold positive, predicted negative (0.94)

### unseen_aspect
- *Apple is unmatched in product quality,aesthetics,craftmanship, and customer service.*  
  aspect **product quality**: gold positive, predicted negative (0.94)
- *Apple "Help" is a mixed bag.*  
  aspect **Apple "Help"**: gold negative, predicted positive (0.78)
- *Logic board utterly fried, cried, and laid down and died.*  
  aspect **Logic board**: gold positive, predicted negative (1.00)

### other
- *They don't just look good; they deliver excellent performance.*  
  aspect **performance**: gold positive, predicted negative (0.55)
- *Apple is unmatched in product quality,aesthetics,craftmanship, and customer service.*  
  aspect **aesthetics**: gold positive, predicted negative (0.91)
