# Error analysis: `roberta-base/joint_restaurants`

## Extraction errors: 261

| Type | n | share |
|---|---|---|
| boundary | 125 | 47.9% |
| false_positive | 91 | 34.9% |
| false_negative | 45 | 17.2% |

### false_positive
- **reviews** in *I am surprised at the lower reviews because it is definitely better than other places I have tried with higher ratings.*
- **power** in *How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners!*
- **foodies** in *However, being foodies, we were utterly disappointed with the food.*
- **regulars** in *The waiters ALWAYS look angry and even ignore their high-tipping regulars.*
- **silken** in *Montparnasse's desserts--especially the silken creme brulee and paper-thin apple tart--are good enough on their own to make the restaurant worth the trip.*

### false_negative
- **people** in *I trust the people at Go Sushi, it never disappoints.*
- **menu** in *Try the rose roll (not on menu).*
- **waiting** in *Well, it happened because of a graceless manager and a rude bartender who had us waiting 20 minutes for drinks, and then tells us to chill out.*
- **waiting** in *The food is so good and so popular that waiting can really be a nightmare.*
- **place** in *First walking in the place seemed to have great ambience.*

### boundary
- **spicy** in *BEST spicy tuna roll, great asian salad.*
- **tuna roll** in *BEST spicy tuna roll, great asian salad.*
- **sangria's** in *The sangria's - watered down.*
- **portions** in *The portions of the food that came out were mediocre.*
- **food** in *The portions of the food that came out were mediocre.*