# Error analysis: `electra-small\atsc_restaurants_pair`

## Polarity errors: 180 of 1120 aspects

| Primary category | n | share |
|---|---|---|
| neutral_border | 51 | 28.3% |
| mixed_polarity | 48 | 26.7% |
| negation | 27 | 15.0% |
| contrast | 26 | 14.4% |
| implicit | 13 | 7.2% |
| comparative | 9 | 5.0% |
| other | 4 | 2.2% |
| unseen_aspect | 2 | 1.1% |

## Examples

### neutral_border
- *the two waitress's looked like they had been sucking on lemons.*  
  aspect **waitress's**: gold negative, predicted neutral (0.95)
- *Entrees include classics like lasagna, fettuccine Alfredo and chicken parmigiana.*  
  aspect **Entrees**: gold neutral, predicted positive (1.00)
- *Entrees include classics like lasagna, fettuccine Alfredo and chicken parmigiana.*  
  aspect **lasagna**: gold neutral, predicted positive (0.98)

### mixed_polarity
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **drinks**: gold neutral, predicted positive (1.00)
- *A beautiful atmosphere, perfect for drinks and/or appetizers.*  
  aspect **appetizers**: gold neutral, predicted positive (0.98)
- *The absolute worst service I've ever experienced and the food was below average (when they actually gave people the meals they ordered).*  
  aspect **meals**: gold neutral, predicted negative (0.97)

### negation
- *Food was decent, but not great.*  
  aspect **Food**: gold positive, predicted neutral (0.58)
- *I know real Indian food and this wasn't it.*  
  aspect **Indian food**: gold negative, predicted neutral (0.99)
- *Even when the chef is not in the house, the food and service are right on target.*  
  aspect **chef**: gold neutral, predicted positive (0.74)

### contrast
- *Great food but the service was dreadful!*  
  aspect **food**: gold positive, predicted negative (0.50)
- *The food did take a few extra minutes to come, but the cute waiters' jokes and friendliness made up for it.*  
  aspect **food**: gold neutral, predicted negative (0.88)
- *Yes, they're a bit more expensive then typical, but then again, so is their food.*  
  aspect **food**: gold positive, predicted negative (0.82)

### implicit
- *The sangria's - watered down.*  
  aspect **sangria**: gold negative, predicted positive (0.91)
- *The steak melted in my mouth.*  
  aspect **steak**: gold positive, predicted negative (0.96)
- *Anywhere else, the prices would be 3x as high!*  
  aspect **prices**: gold positive, predicted negative (0.99)

### comparative
- *The staff should be a bit more friendly.*  
  aspect **staff**: gold negative, predicted positive (1.00)
- *Frankly, the chinese food here is something I can make better at home.*  
  aspect **chinese food**: gold negative, predicted positive (0.99)
- *Coffee is a better deal than overpriced Cosi sandwiches.*  
  aspect **Cosi sandwiches**: gold negative, predicted positive (0.91)

### other
- *Dessert was also to die for!*  
  aspect **Dessert**: gold positive, predicted negative (0.77)
- *How can hope to stay in business with service like this?*  
  aspect **service**: gold negative, predicted positive (0.81)
- *If your looking for nasty high priced food with a dash of ghetto scenery cheap BX A$$ this is the place to be!!*  
  aspect **priced**: gold negative, predicted positive (0.49)

### unseen_aspect
- *Save room for deserts - they're to die for.*  
  aspect **deserts**: gold positive, predicted negative (0.57)
- *The lone argentine chorizo appetizer at $8.95 was a heavy fennel flavored Italian sausage like the ones that sell for $2.99/lb at the store.*  
  aspect **fennel flavored Italian sausage**: gold negative, predicted positive (0.80)
