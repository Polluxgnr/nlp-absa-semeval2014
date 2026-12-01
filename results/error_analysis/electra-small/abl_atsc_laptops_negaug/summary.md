# Error analysis: `electra-small/abl_atsc_laptops_negaug`

## Polarity errors: 169 of 638 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 53 | 31.4% |
| negation | 37 | 21.9% |
| mixed_polarity | 29 | 17.2% |
| contrast | 21 | 12.4% |
| comparative | 12 | 7.1% |
| implicit | 12 | 7.1% |
| other | 3 | 1.8% |
| unseen_aspect | 2 | 1.2% |

## Examples

### neutral_border
- *This laptop has only 2 USB ports, and they are both on the same side.*  
  aspect **USB ports**: gold negative, predicted neutral (0.94)
- *The criticism has waned, and now I'd be the first to recommend an Air for truly portable computing.*  
  aspect **portable computing**: gold positive, predicted neutral (0.61)
- *It's been time for a new laptop, and the only debate was which size of the Mac laptops, and whether to spring for the retina display.*  
  aspect **size**: gold neutral, predicted negative (0.87)

### negation
- *No installation disk (DVD) is included.*  
  aspect **installation disk (DVD)**: gold neutral, predicted negative (0.89)
- *Sure it's not light and slim but the features make up for it 100%.*  
  aspect **features**: gold positive, predicted negative (0.94)
- *The Apple engineers have not yet discovered the delete key.*  
  aspect **delete key**: gold negative, predicted neutral (0.73)

### mixed_polarity
- *From the speed to the multi touch gestures this operating system beats Windows easily.*  
  aspect **Windows**: gold negative, predicted positive (0.88)
- *I opted for the SquareTrade 3-Year Computer Accidental Protection Warranty ($1500-2000) which also support "accidents" like drops and spills that are NOT covered by AppleCare.*  
  aspect **SquareTrade 3-Year Computer Accidental Protection Warranty**: gold positive, predicted neutral (0.89)
- *Apple removed the DVD drive Firewire port (will work with adapter) and put the SDXC slot in a silly position on the back.*  
  aspect **DVD drive Firewire port**: gold neutral, predicted negative (0.52)

### contrast
- *However, I can refute that OSX is "FAST".*  
  aspect **OSX**: gold negative, predicted positive (1.00)
- *HOWEVER I chose two day shipping and it took over a week to arrive.*  
  aspect **shipping**: gold negative, predicted neutral (0.56)
- *I like coming back to Mac OS but this laptop is lacking in speaker quality compared to my $400  old HP laptop.*  
  aspect **Mac OS**: gold positive, predicted negative (0.98)

### comparative
- *Other than not being a fan of click pads (industry standard these days) and the lousy internal speakers, it's hard for me to find things about this notebook I don't like, especially considering the $350 price tag.*  
  aspect **price tag**: gold positive, predicted negative (0.99)
- *On start up it asks endless questions just so itune can sell you more of their products.*  
  aspect **start up**: gold negative, predicted positive (0.99)
- *On start up it asks endless questions just so itune can sell you more of their products.*  
  aspect **itune**: gold negative, predicted positive (0.93)

### implicit
- *The baterry is very longer.*  
  aspect **baterry**: gold positive, predicted negative (0.96)
- *Apple is unmatched in product quality,aesthetics,craftmanship, and customer service.*  
  aspect **craftmanship**: gold positive, predicted negative (0.99)
- *Apple is unmatched in product quality,aesthetics,craftmanship, and customer service.*  
  aspect **customer service**: gold positive, predicted negative (0.99)

### other
- *They don't just look good; they deliver excellent performance.*  
  aspect **performance**: gold positive, predicted negative (0.98)
- *Apple is unmatched in product quality,aesthetics,craftmanship, and customer service.*  
  aspect **aesthetics**: gold positive, predicted negative (0.99)
- *The smaller size was a bonus because of space restrictions.*  
  aspect **size**: gold positive, predicted negative (0.72)

### unseen_aspect
- *Apple is unmatched in product quality,aesthetics,craftmanship, and customer service.*  
  aspect **product quality**: gold positive, predicted negative (0.99)
- *Logic board utterly fried, cried, and laid down and died.*  
  aspect **Logic board**: gold positive, predicted negative (0.99)
