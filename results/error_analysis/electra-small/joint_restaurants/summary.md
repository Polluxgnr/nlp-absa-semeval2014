# Error analysis: `electra-small/joint_restaurants`

## Extraction errors: 307

| Type | n | share |
|---|---|---|
| boundary | 136 | 44.3% |
| false_positive | 115 | 37.5% |
| false_negative | 56 | 18.2% |

### false_positive
- **Sushi** in *I trust the people at Go Sushi, it never disappoints.*
- **Sushi** in *Anytime and everytime I find myself in the neighborhood I will go to Sushi Rose for fresh sushi and great portions all at a reasonable price.*
- **lemons** in *the two waitress's looked like they had been sucking on lemons.*
- **reviews** in *I am surprised at the lower reviews because it is definitely better than other places I have tried with higher ratings.*
- **Harumi Sushi** in *Harumi Sushi has the freshest and most delicious array of sushi in NYC.*

### false_negative
- **people** in *I trust the people at Go Sushi, it never disappoints.*
- **taste** in *Only suggestion is that you skip the dessert, it was overpriced and fell short on taste.*
- **waiting** in *Well, it happened because of a graceless manager and a rude bartender who had us waiting 20 minutes for drinks, and then tells us to chill out.*
- **place** in *it is a cozy place to go with a couple of friends.*
- **wait** in *Service is excellent, no wait, and you get a lot for the price.*

### boundary
- **esp lychee martini** in *I love the drinks, esp lychee martini, and the food is also VERY good.*
- **entertainment** in *Once we sailed, the top-notch food and live entertainment sold us on a unforgettable evening.*
- **portions** in *The portions of the food that came out were mediocre.*
- **food** in *The portions of the food that came out were mediocre.*
- **waitress** in *the two waitress's looked like they had been sucking on lemons.*