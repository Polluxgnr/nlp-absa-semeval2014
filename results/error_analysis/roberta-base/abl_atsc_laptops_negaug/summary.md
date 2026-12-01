# Error analysis: `roberta-base/abl_atsc_laptops_negaug`

## Polarity errors: 124 of 638 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 46 | 37.1% |
| negation | 31 | 25.0% |
| mixed_polarity | 19 | 15.3% |
| contrast | 15 | 12.1% |
| comparative | 8 | 6.5% |
| implicit | 3 | 2.4% |
| other | 1 | 0.8% |
| unseen_aspect | 1 | 0.8% |

## Examples

### neutral_border
- *It is really thick around the battery.*  
  aspect **battery**: gold neutral, predicted negative (0.68)
- *The only issue came when I tried scanning to the mac.*  
  aspect **scanning**: gold negative, predicted neutral (0.55)
- *I think this is about as good as it gets at anything close to this price point.*  
  aspect **price point**: gold neutral, predicted positive (0.72)

### negation
- *No installation disk (DVD) is included.*  
  aspect **installation disk (DVD)**: gold neutral, predicted negative (0.99)
- *Took a long time trying to decide between one with retina display and one without.*  
  aspect **retina display**: gold neutral, predicted negative (0.74)
- *It feels cheap, the keyboard is not very sensitive.*  
  aspect **keyboard**: gold negative, predicted positive (0.80)

### mixed_polarity
- *From the speed to the multi touch gestures this operating system beats Windows easily.*  
  aspect **Windows**: gold negative, predicted positive (0.58)
- *I opted for the SquareTrade 3-Year Computer Accidental Protection Warranty ($1500-2000) which also support "accidents" like drops and spills that are NOT covered by AppleCare.*  
  aspect **SquareTrade 3-Year Computer Accidental Protection Warranty**: gold positive, predicted neutral (0.82)
- *Apple removed the DVD drive Firewire port (will work with adapter) and put the SDXC slot in a silly position on the back.*  
  aspect **DVD drive Firewire port**: gold neutral, predicted negative (0.82)

### contrast
- *Yes, that's a good thing, but it's made from aluminum that scratches easily.*  
  aspect **aluminum**: gold negative, predicted positive (1.00)
- *I like coming back to Mac OS but this laptop is lacking in speaker quality compared to my $400  old HP laptop.*  
  aspect **Mac OS**: gold positive, predicted negative (0.72)
- *(but Office can be purchased) IF I ever need a laptop again I am for sure purchasing another Toshiba!!*  
  aspect **Office**: gold neutral, predicted positive (0.71)

### comparative
- *Other than not being a fan of click pads (industry standard these days) and the lousy internal speakers, it's hard for me to find things about this notebook I don't like, especially considering the $350 price tag.*  
  aspect **price tag**: gold positive, predicted negative (0.98)
- *It has all the expected features and more +plus a wide screen and more than roomy keyboard.*  
  aspect **keyboard**: gold positive, predicted negative (0.97)
- *Price was higher when purchased on MAC when compared to price showing on PC when I bought this product.*  
  aspect **price**: gold positive, predicted negative (1.00)

### implicit
- *The baterry is very longer.*  
  aspect **baterry**: gold positive, predicted negative (1.00)
- *Within a few hours I was using the gestures unconsciously.*  
  aspect **gestures**: gold positive, predicted negative (0.72)
- *The price is 200 dollars down.*  
  aspect **price**: gold positive, predicted negative (0.95)

### other
- *THE CUSTOMER SERVICE IS TERRIFIC!!*  
  aspect **CUSTOMER SERVICE**: gold positive, predicted negative (1.00)

### unseen_aspect
- *Logic board utterly fried, cried, and laid down and died.*  
  aspect **Logic board**: gold positive, predicted negative (1.00)
