# Colombian Market Price Report — Recipe Ingredients
**Date:** 2026-06-25  
**Exchange rate used:** COP 3,430 / USD (TRM June 17, 2026 — source: dolar-colombia.com)  
**Purpose:** Benchmark current Colombian wholesale/retail prices for 8 recipe ingredients against existing `data/ingredients.csv` cost entries.

---

## Summary Table

| Ingredient | Category | CSV Price (USD/kg) | Colombian Price (COP/kg) | Colombian Price (USD/kg) | Price Type | Δ% vs CSV | Source |
|---|---|:---:|:---:|:---:|---|:---:|---|
| Quinoa Flour | Grano | 5.50 | 8,781–12,282 | 2.56–3.58 | Wholesale | **−35 to −54%** | SelinaWamucii.com, Jun 2026 |
| Yellow Maize pregelatinized | Grano | 3.30 | ~2,402 (raw grain) | ~0.70 raw / est. 2.0–3.2 processed | Commodity (raw) + processing est. | **−3 to −39%** | AgroNegocios.co |
| Lentil Flour | Proteína | 19.00 | 12,117 | 3.53 | Wholesale bulk (25 kg) | **−81%** | Frutos & Semillas, Itagüí |
| Plantain Flour (harina de plátano verde) | Grano/Harina | 20.00 | ~6,200–13,700 | 1.80–4.00 | Export FOB / domestic est. | **−80 to −91%** | B2Colombia / Shiva.com.co |
| Moringa Leaf Powder | Suplemento | 7.00 | 38,000 (1 kg retail) | 11.08 | Retail consumer | **+58%** | Vittali.com.co |
| Panela Powder | Edulcorante | 15.00 | 6,616 | 1.93 | Wholesale bulk (25 kg) | **−87%** | Blackmill SAS, Medellín |
| Spray-dried Sunflower Oil | Grasa | 20.00 | Quote-only | ~8–15 est. | Industrial B2B (no public price) | N/A | ALSEC, Bogotá/Medellín |
| Skimmed Cow's Milk Powder | Lácteo | 3.25 | 43,069 (retail) / ~8,618–10,051 (import) | 2.51–2.93 (international import) | Import price (bulk) | **−10 to −23%** | Fedegán / ContextoGanadero |

> **Δ% vs CSV:** percentage difference of the best available market price relative to the CSV entry. Negative = market is cheaper than CSV.

---

## Per-Ingredient Detail

### 1. Quinoa Flour (Harina de Quinoa)
- **Colombian wholesale (2026):** USD 2.56–3.58/kg → COP 8,781–12,282/kg  
- **Colombian retail (2026):** USD 3.65–5.11/kg → COP 12,520–17,532/kg  
- **MercadoLibre consumer pack (1 kg):** COP 39,900 = USD 11.63/kg  
- **El Molino Verde (small pack ~250–500 g):** COP 10,300 (quantity unclear)  
- **CSV value:** USD 5.50/kg  
- **Verdict:** CSV is **above retail wholesale**. Market wholesale is ~USD 2.56–3.58/kg. Likely sourced at a premium or from an international specialty supplier. **Recommend updating CSV to USD 3.00–3.60/kg** for Colombian-origin wholesale.
- **Sources:** [SelinaWamucii June 2026](https://www.selinawamucii.com/es/perspectivas/precios/colombia/harina-de-quinua), usetorg.com, MercadoLibre CO

---

### 2. Yellow Maize Pregelatinized (Maíz Amarillo Pregelatinizado)
- **Raw yellow maize (AgroNegocios.co, 2026):** COP 2,401.83/kg = USD 0.70/kg  
- **Pregelatinized form:** No direct Colombian price found. Pregelatinization involves cooking, drum-drying or extrusion, adding significant processing cost (typically 3–5× raw grain).  
- **Estimated wholesale for pregelatinized:** COP 7,000–11,000/kg = USD 2.04–3.21/kg  
- **International pregelatinized starch benchmark:** ~USD 1.50–4.00/kg depending on volume  
- **CSV value:** USD 3.30/kg  
- **Verdict:** CSV value is **plausible** and falls within estimated processed range. No direct price discrepancy identified, but a supplier quote from a Colombian pregelatinized grain processor (e.g. Granobles, INDUSTRIA HARINERA) is recommended to confirm.
- **Sources:** [AgroNegocios.co](https://www.agronegocios.co/precios/maiz-amarillo-trillado), Fenalce Datos al Grano 2024B

---

### 3. Lentil Flour (Harina de Lenteja)
- **Colombian bulk wholesale (25 kg bag):** COP 302,918 / 25 kg = **COP 12,117/kg = USD 3.53/kg**  
- **Retail small pack (~250–500 g, El Molino Verde):** COP 7,700 (likely 250 g → COP 30,800/kg = USD 8.98/kg retail)  
- **Whole dried lentils (not flour):** COP 5,900/kg = USD 1.72/kg  
- **CSV value:** USD 19.00/kg  
- **Verdict:** ⚠️ **MAJOR DISCREPANCY — CSV is 438% above Colombian bulk wholesale.** The bulk 25-kg wholesale price of USD 3.53/kg is the most relevant B2B price. The CSV entry of $19.00 appears to be either a legacy error, a very small-quantity premium, or based on an international specialty supplier. **Strongly recommend updating CSV to USD 3.50–5.00/kg.**
- **Sources:** [Frutos & Semillas, Itagüí (Antioquia)](https://frutosysemillas.com/products/bulto-de-harina-de-lenteja-25-kg)

---

### 4. Plantain Flour (Harina de Plátano Verde)
- **Colombian export price (B2Colombia, FOB, 20 MT minimum):** USD 1,800/ton = **USD 1.80/kg**  
- **Colombian retail consumer pack (Shiva.com.co, ~500 g):** from COP 7,600 → ~COP 15,200/kg = USD 4.43/kg  
- **Estimated B2B domestic wholesale:** USD 2.00–4.50/kg for quantities <5 MT  
- **CSV value:** USD 20.00/kg  
- **Verdict:** ⚠️ **MAJOR DISCREPANCY — CSV is 444–1011% above market.** Colombian export FOB at $1.80/kg and domestic retail ~$4.43/kg both indicate the CSV value of $20/kg is far out of range. **Recommend updating CSV to USD 3.00–6.00/kg** for small-lot domestic B2B (recognizing the ingredient is specialty but widely grown in Urabá, Chocó, and Valle del Cauca).
- **Sources:** [B2Colombia / Comercializadora Vivaldi Global](https://b2colombia.com/hotsite/comercializadora66/harina-de-platano-100-natural-de-origen-), [Shiva.com.co](https://shiva.com.co)

---

### 5. Moringa Leaf Powder (Polvo de Hoja de Moringa)
- **Colombian retail (Vittali.com.co, 1 kg):** COP 38,000 = **USD 11.08/kg**  
- **Colombian retail (EcoSapiens, 370 g):** COP 50,000 → COP 135,135/kg = USD 39.40/kg (boutique eco-retail)  
- **Estimated Colombian B2B/wholesale:** USD 6–9/kg (applying 30–50% retail discount for bulk)  
- **Global B2B reference (India wholesale):** USD 1.26–5.79/kg (Tridge, 2025); landed Colombia adds freight + duties  
- **CSV value:** USD 7.00/kg  
- **Verdict:** CSV value of $7.00/kg is **reasonable** for Colombian B2B sourcing of imported moringa powder (most Colombian moringa comes from Egypt/India). Retail is much higher. No domestic wholesale price listing found (SelinaWamucii shows $0 — data gap for Colombia).  
- **Sources:** [Vittali.com.co](https://vittali.com.co/product/moringa-en-polvo-100-pura), [Tridge global](https://www.tridge.com/market-overview/fresh-moringa), SelinaWamucii.com

---

### 6. Panela Powder (Azúcar No Centrifugada en Polvo)
- **Blackmill SAS (Medellín, 25 kg wholesale sack):** COP 165,400 / 25 kg = **COP 6,616/kg = USD 1.93/kg**  
- **UPRA/Fedepanela average producer cost (2021):** COP 2,299/kg = USD 0.67/kg (farm gate)  
- **Retail pulverized panela (small packs, Abastece.co):** ~COP 8,000–15,000/kg  
- **CSV value:** USD 15.00/kg  
- **Verdict:** ⚠️ **MAJOR DISCREPANCY — CSV is 677% above wholesale.** Panela is Colombia's most abundant domestic sweetener with ~1 million tonnes/year production. Bulk powder wholesale at USD 1.93/kg is well-established. Even retail is under USD 4.37/kg. **Strongly recommend updating CSV to USD 2.00–3.50/kg.**
- **Sources:** [Blackmill SAS e-commerce](https://www.blackmill.com.co/shop/301145-panela-polvo-saco-de-25-kg-blackmill-31), [UPRA Fedepanela 2025](https://upra.gov.co/sites/default/files/2025-04/01_PptGenCanaPan_.pdf)

---

### 7. Spray-Dried Sunflower Oil (Aceite de Girasol Atomizado)
- **ALSEC (Bogotá/Medellín) — Colombian B2B industrial supplier:** Product confirmed available in 25 kg commercial packs. **Price is quote-only; not published online.**  
- **Global benchmark for spray-dried/powdered sunflower oil:** USD 8–18/kg depending on fat content and carrier (maltodextrin)  
- **CSV value:** USD 20.00/kg  
- **Verdict:** No public Colombian price found. ALSEC is the primary identified Colombian supplier. Price is B2B quote-dependent. The CSV value of $20/kg is **on the high end** of global benchmarks but plausible for a specialty encapsulated fat. **Contact ALSEC directly** ([alsec.com.co](https://alsec.com.co)) for a formal quotation.
- **Sources:** [ALSEC Colombia](https://alsec.com.co/product/aceite-de-girasol), QuimiNet Colombia providers listing

---

### 8. Skimmed Cow's Milk Powder (Leche Descremada en Polvo)
- **International import price (Fedegán / CLAL, early 2025):** EU: USD 2,508/ton = **USD 2.51/kg**; USA: USD 2,934/ton = **USD 2.93/kg**  
- **Colanta 25 kg institutional bag (Diez Equis, Colombia):** No online price listed; confirmed available for B2B  
- **AgroNegocios.co commodity tracker (general milk powder, retail):** COP 43,069/kg = USD 12.55/kg (likely retail consumer pricing)  
- **Note:** Colombia imports most of its industrial SMP; the landed price in Colombia would be international price + 2–4% tariff + freight → approx. **USD 2.60–3.20/kg** for industrial buyers post-2025 tariff reduction (TLC/US tariff removed Jan 17, 2025)  
- **CSV value:** USD 3.25/kg  
- **Verdict:** CSV value is **within range** (~10–23% above landed import price). This likely reflects a small sourcing premium for non-bulk purchasing. No immediate update required; value is defensible.  
- **Sources:** [ContextoGanadero](https://www.contextoganadero.com/economia/importaciones-lacteas-inician-2025-con-sorpresa), [Fedegán-FNG data via CLAL], [AgroNegocios.co](https://www.agronegocios.co/precios/leche-en-polvo)

---

## Recommended CSV Updates

The following `cost_per_kg_usd` entries in `data/ingredients.csv` appear significantly misaligned with current Colombian market data and should be reviewed:

| Ingredient | Current CSV (USD/kg) | Recommended Range (USD/kg) | Urgency |
|---|:---:|:---:|---|
| Lentil Flour | 19.00 | 3.50–5.00 | 🔴 High — 438% above wholesale |
| Panela Powder | 15.00 | 2.00–3.50 | 🔴 High — 677% above wholesale |
| Plantain Flour | 20.00 | 3.00–6.00 | 🔴 High — 444–1011% above market |
| Quinoa Flour | 5.50 | 3.00–3.60 | 🟡 Medium — above wholesale, within retail |
| Skimmed Milk Powder | 3.25 | 2.60–3.20 | 🟢 Low — slightly above import cost |
| Moringa Leaf Powder | 7.00 | 6.00–9.00 | 🟢 Low — reasonable for Colombian B2B |
| Yellow Maize pregelatinized | 3.30 | 2.00–3.50 (est.) | 🟡 Medium — plausible but unverified |
| Spray-dried Sunflower Oil | 20.00 | 8.00–18.00 (global est.) | 🟡 Medium — requires ALSEC quotation |

---

## Notes & Limitations

- Prices reflect June 2026 conditions. TRM used: **COP 3,430/USD** (June 17, 2026).  
- All prices are ex-VAT unless stated otherwise.  
- "Wholesale" prices represent bulk B2B quantities (typically 25 kg bags or pallet volumes).  
- Retail consumer prices are provided for context only and are not appropriate for recipe costing.  
- Spray-dried sunflower oil has no public Colombian price listing — **formal quotation from ALSEC required**.  
- Pregelatinized yellow maize price was not found directly; the figure presented is an estimate from raw grain + processing premium.  
- Moringa prices in Colombia have a wide spread (domestic cultivation is limited; most supply is imported).
