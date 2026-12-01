# Error analysis: `roberta-base/ate_laptops`

## Extraction errors: 151

| Type | n | share |
|---|---|---|
| boundary | 73 | 48.3% |
| false_negative | 52 | 34.4% |
| false_positive | 26 | 17.2% |

### false_positive
- **Apple engineers** in *The Apple engineers have not yet discovered the delete key.*
- **charging** in *The battery life is excellent- 6-7 hours without charging.*
- **receiver** in *The receiver was full of superlatives for the quality and performance.*
- **air flow** in *Be sure to have good air flow where ever you put it.*
- **production** in *What angers me more than anything else is that I spent all those years hating MACs when I could have been getting a lot more production with a whole lot less grief!*

### false_negative
- **works** in *Super light, super sexy and everything just works.*
- **mountain lion** in *But the mountain lion is just too slow.*
- **works** in *This thing is awesome, everything always works, everything is always easy to set up, everything is compatible, its literally everything I could ask for.*
- **portable computing** in *The criticism has waned, and now I'd be the first to recommend an Air for truly portable computing.*
- **look** in *They don't just look good; they deliver excellent performance.*

### boundary
- **installation disk** in *No installation disk (DVD) is included.*
- **OS** in *Works well, and I am extremely happy to be back to an apple OS.*
- **keys** in *I have had it over a year now with out a Glitch of any kind..I love the lit up keys and screen display...this thing is Fast and clear as can be.*
- **SquareTrade** in *I opted for the SquareTrade 3-Year Computer Accidental Protection Warranty ($1500-2000) which also support "accidents" like drops and spills that are NOT covered by AppleCare.*
- **Protection Warranty** in *I opted for the SquareTrade 3-Year Computer Accidental Protection Warranty ($1500-2000) which also support "accidents" like drops and spills that are NOT covered by AppleCare.*