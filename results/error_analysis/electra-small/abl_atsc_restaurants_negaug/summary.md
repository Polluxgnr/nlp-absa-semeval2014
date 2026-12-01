# Error analysis: `electra-small/abl_atsc_restaurants_negaug`

## Polarity errors: 205 of 1120 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 61 | 29.8% |
| mixed_polarity | 49 | 23.9% |
| negation | 34 | 16.6% |
| contrast | 30 | 14.6% |
| implicit | 15 | 7.3% |
| comparative | 9 | 4.4% |
| other | 4 | 2.0% |
| unseen_aspect | 3 | 1.5% |

## Examples

### neutral_border
- *How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners!*  
  aspect **lunch**: gold negative, predicted neutral (0.90)
- *How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners!*  
  aspect **dinners**: gold negative, predicted neutral (0.88)
- *Entrees include classics like lasagna, fettuccine Alfredo and chicken parmigiana.*  
  aspect **Entrees**: gold neutral, predicted positive (0.99)

### mixed_polarity
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **drinks**: gold neutral, predicted positive (0.99)
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **appetizers**: gold neutral, predicted positive (0.97)
- *Well, it happened because of a graceless manager and a rude bartender who had us waiting 20 minutes for drinks, and then tells us to chill out.*  
  aspect **drinks**: gold neutral, predicted negative (0.66)

### negation
- *Try the rose roll (not on menu).*  
  aspect **menu**: gold neutral, predicted positive (0.52)
- *Our waiter was friendly and it is a shame that he didnt have a supportive staff to work with.*  
  aspect **staff**: gold negative, predicted positive (0.48)
- *I know real Indian food and this wasn't it.*  
  aspect **Indian food**: gold negative, predicted neutral (0.98)

### contrast
- *Certainly not the best sushi in New York, however, it is always fresh, and the place is very clean, sterile.*  
  aspect **place**: gold positive, predicted negative (0.53)
- *While there's a decent menu, it shouldn't take ten minutes to get your drinks and 45 for a dessert pizza.*  
  aspect **drinks**: gold neutral, predicted positive (0.55)
- *While there's a decent menu, it shouldn't take ten minutes to get your drinks and 45 for a dessert pizza.*  
  aspect **dessert pizza**: gold neutral, predicted positive (0.61)

### implicit
- *The sangria's - watered down.*  
  aspect **sangria**: gold negative, predicted positive (0.94)
- *The steak melted in my mouth.*  
  aspect **steak**: gold positive, predicted negative (0.95)
- *Anywhere else, the prices would be 3x as high!*  
  aspect **prices**: gold positive, predicted negative (0.98)

### comparative
- *The staff should be a bit more friendly.*  
  aspect **staff**: gold negative, predicted positive (0.96)
- *Frankly, the chinese food here is something I can make better at home.*  
  aspect **chinese food**: gold negative, predicted positive (0.98)
- *Coffee is a better deal than overpriced Cosi sandwiches.*  
  aspect **Cosi sandwiches**: gold negative, predicted positive (0.51)

### other
- *At night the atmoshere changes turning into this hidden jewel that is waiting to be discovered.*  
  aspect **atmoshere**: gold positive, predicted negative (0.53)
- *If your looking for nasty high priced food with a dash of ghetto scenery cheap BX A$$ this is the place to be!!*  
  aspect **priced**: gold negative, predicted positive (0.86)
- *If your looking for nasty high priced food with a dash of ghetto scenery cheap BX A$$ this is the place to be!!*  
  aspect **food**: gold negative, predicted positive (0.90)

### unseen_aspect
- *The lone argentine chorizo appetizer at $8.95 was a heavy fennel flavored Italian sausage like the ones that sell for $2.99/lb at the store.*  
  aspect **argentine chorizo appetizer**: gold negative, predicted positive (0.46)
- *The lone argentine chorizo appetizer at $8.95 was a heavy fennel flavored Italian sausage like the ones that sell for $2.99/lb at the store.*  
  aspect **fennel flavored Italian sausage**: gold negative, predicted positive (0.59)
- *The decoration was feeling like we was on the Cairo, actually the street is part of that adventure.*  
  aspect **decoration**: gold positive, predicted negative (0.85)
