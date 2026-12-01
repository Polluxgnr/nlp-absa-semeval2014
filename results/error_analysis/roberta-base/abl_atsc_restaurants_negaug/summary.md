# Error analysis: `roberta-base/abl_atsc_restaurants_negaug`

## Polarity errors: 155 of 1120 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 55 | 35.5% |
| mixed_polarity | 40 | 25.8% |
| negation | 24 | 15.5% |
| contrast | 14 | 9.0% |
| implicit | 10 | 6.5% |
| comparative | 9 | 5.8% |
| other | 2 | 1.3% |
| unseen_aspect | 1 | 0.6% |

## Examples

### neutral_border
- *The portions of the food that came out were mediocre.*  
  aspect **portions of the food**: gold neutral, predicted negative (0.97)
- *Entrees include classics like lasagna, fettuccine Alfredo and chicken parmigiana.*  
  aspect **Entrees**: gold neutral, predicted positive (1.00)
- *Entrees include classics like lasagna, fettuccine Alfredo and chicken parmigiana.*  
  aspect **lasagna**: gold neutral, predicted positive (1.00)

### mixed_polarity
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **drinks**: gold neutral, predicted positive (0.99)
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **appetizers**: gold neutral, predicted positive (0.99)
- *Great beer selection too, something like 50 beers.*  
  aspect **beers**: gold neutral, predicted positive (1.00)

### negation
- *Try the rose roll (not on menu).*  
  aspect **menu**: gold neutral, predicted negative (0.84)
- *Food was decent, but not great.*  
  aspect **Food**: gold positive, predicted neutral (0.98)
- *I know real Indian food and this wasn't it.*  
  aspect **Indian food**: gold negative, predicted neutral (0.99)

### contrast
- *The food did take a few extra minutes to come, but the cute waiters' jokes and friendliness made up for it.*  
  aspect **food**: gold neutral, predicted negative (0.99)
- *Yes, they're a bit more expensive then typical, but then again, so is their food.*  
  aspect **food**: gold positive, predicted neutral (0.95)
- *The manager then told us we could order from whatever menu we wanted but by that time we were so annoyed with the waiter and the resturant that we let and went some place else.*  
  aspect **manager**: gold neutral, predicted negative (0.98)

### implicit
- *menu - uneventful, small.*  
  aspect **menu**: gold negative, predicted positive (0.99)
- *How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners!*  
  aspect **lunch**: gold negative, predicted positive (0.71)
- *How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners!*  
  aspect **dinners**: gold negative, predicted positive (0.93)

### comparative
- *The sushi is cut in blocks bigger than my cell phone.*  
  aspect **sushi**: gold negative, predicted neutral (0.99)
- *Frankly, the chinese food here is something I can make better at home.*  
  aspect **chinese food**: gold negative, predicted positive (0.98)
- *We were so happy with our food and were even more thrilled when we saw the bill.*  
  aspect **bill**: gold positive, predicted neutral (0.54)

### other
- *If your looking for nasty high priced food with a dash of ghetto scenery cheap BX A$$ this is the place to be!!*  
  aspect **priced**: gold negative, predicted positive (0.99)
- *If your looking for nasty high priced food with a dash of ghetto scenery cheap BX A$$ this is the place to be!!*  
  aspect **food**: gold negative, predicted positive (0.94)

### unseen_aspect
- *The lone argentine chorizo appetizer at $8.95 was a heavy fennel flavored Italian sausage like the ones that sell for $2.99/lb at the store.*  
  aspect **fennel flavored Italian sausage**: gold negative, predicted positive (0.99)
