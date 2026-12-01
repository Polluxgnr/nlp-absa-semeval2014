# Error analysis: `roberta-base/atsc_laptops_pair`

## Polarity errors: 127 of 638 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 49 | 38.6% |
| negation | 25 | 19.7% |
| contrast | 18 | 14.2% |
| mixed_polarity | 18 | 14.2% |
| comparative | 9 | 7.1% |
| implicit | 5 | 3.9% |
| unseen_aspect | 2 | 1.6% |
| other | 1 | 0.8% |

## Examples

### neutral_border
- *And the fact that Apple is driving the 13" RMBP with the Intel4000 graphic chip seems underpowered (to me.*  
  aspect **Intel4000 graphic chip**: gold negative, predicted neutral (0.52)
- *It is really thick around the battery.*  
  aspect **battery**: gold neutral, predicted positive (1.00)
- *I think this is about as good as it gets at anything close to this price point.*  
  aspect **price point**: gold neutral, predicted negative (0.98)

### negation
- *No installation disk (DVD) is included.*  
  aspect **installation disk (DVD)**: gold neutral, predicted negative (0.98)
- *It feels cheap, the keyboard is not very sensitive.*  
  aspect **keyboard**: gold negative, predicted positive (0.99)
- *And mine had broke but I sent it in under warranty-no problems.*  
  aspect **warranty**: gold positive, predicted neutral (0.86)

### contrast
- *However, I can refute that OSX is "FAST".*  
  aspect **OSX**: gold negative, predicted positive (0.56)
- *Yes, that's a good thing, but it's made from aluminum that scratches easily.*  
  aspect **aluminum**: gold negative, predicted positive (1.00)
- *HOWEVER I chose two day shipping and it took over a week to arrive.*  
  aspect **shipping**: gold negative, predicted neutral (0.42)

### mixed_polarity
- *From the speed to the multi touch gestures this operating system beats Windows easily.*  
  aspect **Windows**: gold negative, predicted positive (0.70)
- *Apple removed the DVD drive Firewire port (will work with adapter) and put the SDXC slot in a silly position on the back.*  
  aspect **DVD drive Firewire port**: gold neutral, predicted negative (0.54)
- *Unfortunately, it runs XP and Microsoft is dropping support next April.*  
  aspect **XP**: gold neutral, predicted negative (0.99)

### comparative
- *Other than not being a fan of click pads (industry standard these days) and the lousy internal speakers, it's hard for me to find things about this notebook I don't like, especially considering the $350 price tag.*  
  aspect **price tag**: gold positive, predicted negative (0.97)
- *On start up it asks endless questions just so itune can sell you more of their products.*  
  aspect **start up**: gold negative, predicted neutral (0.50)
- *On start up it asks endless questions just so itune can sell you more of their products.*  
  aspect **itune**: gold negative, predicted positive (0.46)

### implicit
- *The baterry is very longer.*  
  aspect **baterry**: gold positive, predicted negative (0.99)
- *I would have given it 5 starts was it not for the fact that it had Windows 8*  
  aspect **Windows 8**: gold negative, predicted positive (0.99)
- *3D rendering slows it down considerably.*  
  aspect **3D rendering**: gold negative, predicted positive (1.00)

### unseen_aspect
- *Logic board utterly fried, cried, and laid down and died.*  
  aspect **Logic board**: gold positive, predicted negative (1.00)
- *Since the machine's slim profile is critical to me, that was a problem.*  
  aspect **profile**: gold negative, predicted positive (0.89)

### other
- *THE CUSTOMER SERVICE IS TERRIFIC!!*  
  aspect **CUSTOMER SERVICE**: gold positive, predicted negative (0.97)
