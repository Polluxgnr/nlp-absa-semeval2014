# Error analysis: `roberta-base/joint_laptops`

## Extraction errors: 228

| Type | n | share |
|---|---|---|
| boundary | 107 | 46.9% |
| false_positive | 61 | 26.8% |
| false_negative | 60 | 26.3% |

### false_positive
- **account** in *I'm pretty sure when I bought it, my bank account went 'ouch!*
- **receiver** in *The receiver was full of superlatives for the quality and performance.*
- **ACERS** in *I really like the size and I'm a fan of the ACERS.*
- **money** in *Very powerful especially for the money.*
- **projector** in *And I can attach my projector to it.*

### false_negative
- **apple OS** in *Works well, and I am extremely happy to be back to an apple OS.*
- **works** in *Super light, super sexy and everything just works.*
- **mountain lion** in *But the mountain lion is just too slow.*
- **works** in *This thing is awesome, everything always works, everything is always easy to set up, everything is compatible, its literally everything I could ask for.*
- **portable computing** in *The criticism has waned, and now I'd be the first to recommend an Air for truly portable computing.*

### boundary
- **Windows 8 and** in *Did not enjoy the new Windows 8 and touchscreen functions.*
- **installation disk** in *No installation disk (DVD) is included.*
- **DVD** in *No installation disk (DVD) is included.*
- **OS itself** in *I was extremely happy with the OS itself.*
- **MS Office 2011** in *MS Office 2011 for Mac is wonderful, well worth it.*