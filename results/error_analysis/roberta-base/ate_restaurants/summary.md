# Error analysis: `roberta-base/ate_restaurants`

## Extraction errors: 162

| Type | n | share |
|---|---|---|
| boundary | 76 | 46.9% |
| false_negative | 45 | 27.8% |
| false_positive | 41 | 25.3% |

### false_positive
- **diners** in *As we waited I watched 3 seperate groups of diners discuss how dissapointed they also were.*
- **bar** in *This bar has it all - great drinks, cool atmosphere, excellent service and delicious food.*
- **plate** in *And as SOON as one person is done, she asked to pick up the plate immediately.*
- **heat** in *There was a heat problem to boot, so it was about 40 degrees in the restaurant -- we had to request to uncheck our coats!*
- **money** in *Way too much money for such a terrible meal.*

### false_negative
- **people** in *I trust the people at Go Sushi, it never disappoints.*
- **selection** in *The food is great (big selection, reasonable prices) and the drinks are really good.*
- **vegan options** in *The food was very good and I was pleasantly surprised to see so many vegan options.*
- **waiting** in *Well, it happened because of a graceless manager and a rude bartender who had us waiting 20 minutes for drinks, and then tells us to chill out.*
- **selection** in *They have an excellent selection (the rolls with crab are really great).*

### boundary
- **tuna roll** in *BEST spicy tuna roll, great asian salad.*
- **sangria's** in *The sangria's - watered down.*
- **portions** in *The portions of the food that came out were mediocre.*
- **food** in *The portions of the food that came out were mediocre.*
- **staff** in *From the beginning, we were met by friendly staff memebers, and the convienent parking at Chelsea Piers made it easy for us to get to the boat.*