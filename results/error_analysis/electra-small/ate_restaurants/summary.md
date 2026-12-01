# Error analysis: `electra-small\ate_restaurants`

## Extraction errors: 212

| Type | n | share |
|---|---|---|
| boundary | 92 | 43.4% |
| false_positive | 71 | 33.5% |
| false_negative | 49 | 23.1% |

### false_positive
- **Sushi** in *Anytime and everytime I find myself in the neighborhood I will go to Sushi Rose for fresh sushi and great portions all at a reasonable price.*
- **lemons** in *the two waitress's looked like they had been sucking on lemons.*
- **Harumi Sushi** in *Harumi Sushi has the freshest and most delicious array of sushi in NYC.*
- **wasted** in *Two wasted steaks -- what a crime!*
- **buses** in *We love it, and took buses and cabs to get there.*

### false_negative
- **people** in *I trust the people at Go Sushi, it never disappoints.*
- **Tart of the Day** in *Desserts are almost incredible: my personal favorite is their Tart of the Day.*
- **waiting** in *Well, it happened because of a graceless manager and a rude bartender who had us waiting 20 minutes for drinks, and then tells us to chill out.*
- **interior** in *Intimate but charming interior with extremely friendly and attentive service.*
- **selection** in *The menu is great, with a good selection, and everything that I have tried is absolutely delicious.*

### boundary
- **portions** in *The portions of the food that came out were mediocre.*
- **food** in *The portions of the food that came out were mediocre.*
- **waitress** in *the two waitress's looked like they had been sucking on lemons.*
- **of** in *Harumi Sushi has the freshest and most delicious array of sushi in NYC.*
- **sushi** in *Harumi Sushi has the freshest and most delicious array of sushi in NYC.*