# Error analysis: `roberta-base/atsc_restaurants_pair`

## Polarity errors: 154 of 1120 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 61 | 39.6% |
| mixed_polarity | 39 | 25.3% |
| negation | 22 | 14.3% |
| contrast | 15 | 9.7% |
| comparative | 7 | 4.5% |
| implicit | 6 | 3.9% |
| other | 3 | 1.9% |
| unseen_aspect | 1 | 0.6% |

## Examples

### neutral_border
- *The portions of the food that came out were mediocre.*  
  aspect **portions of the food**: gold neutral, predicted negative (0.98)
- *How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners!*  
  aspect **dinners**: gold negative, predicted neutral (0.85)
- *Entrees include classics like lasagna, fettuccine Alfredo and chicken parmigiana.*  
  aspect **Entrees**: gold neutral, predicted positive (0.94)

### mixed_polarity
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **drinks**: gold neutral, predicted positive (0.98)
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **appetizers**: gold neutral, predicted positive (0.62)
- *Great beer selection too, something like 50 beers.*  
  aspect **beers**: gold neutral, predicted positive (1.00)

### negation
- *Food was decent, but not great.*  
  aspect **Food**: gold positive, predicted neutral (0.97)
- *I know real Indian food and this wasn't it.*  
  aspect **Indian food**: gold negative, predicted neutral (0.98)
- *Even when the chef is not in the house, the food and service are right on target.*  
  aspect **chef**: gold neutral, predicted positive (0.67)

### contrast
- *While there's a decent menu, it shouldn't take ten minutes to get your drinks and 45 for a dessert pizza.*  
  aspect **dessert pizza**: gold neutral, predicted positive (0.95)
- *The food did take a few extra minutes to come, but the cute waiters' jokes and friendliness made up for it.*  
  aspect **food**: gold neutral, predicted negative (0.87)
- *Yes, they're a bit more expensive then typical, but then again, so is their food.*  
  aspect **food**: gold positive, predicted neutral (0.77)

### comparative
- *I've had better Japanese food at a mall food court.*  
  aspect **Japanese food**: gold negative, predicted neutral (0.59)
- *new hamburger with special sauce is ok - at least better than big mac!*  
  aspect **new hamburger with special sauce**: gold positive, predicted neutral (0.90)
- *Tables are close, so you better be comfortable bumping elbows with other patrons.*  
  aspect **Tables**: gold negative, predicted positive (0.61)

### implicit
- *How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners!*  
  aspect **lunch**: gold negative, predicted positive (0.69)
- *Anywhere else, the prices would be 3x as high!*  
  aspect **prices**: gold positive, predicted negative (1.00)
- *THE BANANA PUDDING THEY SERVE HAS NEVER SEEN AN OVEN,THE CRABCAKES ARE WAY OVER SALTED AND DON'T GET ME STARTED ON THE VERY GREASY MAC AND CHEESE.*  
  aspect **MAC AND CHEESE**: gold negative, predicted positive (1.00)

### other
- *If your looking for nasty high priced food with a dash of ghetto scenery cheap BX A$$ this is the place to be!!*  
  aspect **priced**: gold negative, predicted positive (1.00)
- *If your looking for nasty high priced food with a dash of ghetto scenery cheap BX A$$ this is the place to be!!*  
  aspect **food**: gold negative, predicted positive (0.99)
- *For someone who used to hate Indian food, Baluchi's has changed my mid.*  
  aspect **Indian food**: gold positive, predicted negative (0.90)

### unseen_aspect
- *The lone argentine chorizo appetizer at $8.95 was a heavy fennel flavored Italian sausage like the ones that sell for $2.99/lb at the store.*  
  aspect **fennel flavored Italian sausage**: gold negative, predicted positive (0.98)
