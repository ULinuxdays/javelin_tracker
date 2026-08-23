---
name: ui-cloner
description: Clone, replicate, and implement UI designs from screenshots or reference images with high fidelity. Use this skill whenever a user uploads a screenshot, image, mockup, or design file and wants it turned into working code. Also use when a user says "copy this design", "make it look like this", "implement this UI", "recreate this", "match this style", or shows any visual reference they want reproduced. Combines pixel-accurate analysis with production-grade frontend implementation.
---

# UI Design Cloner

This skill turns screenshots and design references into working, production-grade code. The goal is maximum visual fidelity — the output should look as close to the reference image as possible.

## Step 1: Analyze the Screenshot Thoroughly

Before writing a single line of code, study the image carefully and extract:

### Layout & Structure
- Overall layout pattern (grid, flexbox, sidebar, centered column, etc.)
- Number of sections/panels/cards
- Relative sizing and proportions
- Spacing patterns (tight, airy, consistent margins)
- Alignment (left-aligned, centered, mixed)

### Typography
- Font weights visible (thin, regular, medium, bold, black)
- Font size hierarchy (heading sizes, body, captions)
- Letter spacing (tight, normal, loose)
- Line heights
- Text colors and contrast

### Colors
- Extract the exact color palette: backgrounds, surfaces, text, borders, accents
- Primary and secondary brand colors
- Shadow colors and opacity
- Gradient directions and stops if present

### Components
- Identify every UI component: buttons, inputs, cards, tables, navbars, modals, badges, toggles, etc.
- Note their states if visible (active, hover, disabled)
- Border radius values (sharp, subtle, rounded, pill)
- Border styles and widths
- Shadow depth and spread

### Icons & Images
- Note icon style (outlined, filled, rounded, sharp)
- Approximate sizes
- Use matching icons from a CDN (Lucide, Heroicons, Feather, Font Awesome)

### Interactions (infer from context)
- What elements are likely interactive?
- What hover states likely exist?
- Add tasteful micro-interactions if they'd be expected

## Step 2: Plan Before Coding

Write out a brief implementation plan:
1. CSS approach (custom properties + clean vanilla CSS)
2. Font source (Google Fonts — pick the closest match)
3. Icon library (Lucide via CDN, or Font Awesome if better suited)
4. Any components that need special attention

## Step 3: Implement

### General rules
- **Always output a single HTML file** — all CSS in a `<style>` block, all JS in a `<script>` block
- Use CSS custom properties (`--color-primary`, `--spacing-md`, etc.) for the extracted palette
- Get the overall structure, layout, and feel right — exact pixel-perfection is not required
- You have creative liberty on details: improve font pairings, refine spacing, enhance hover states, add tasteful polish the screenshot may lack
- The goal is: "This is clearly the same design, but implemented really well"

### Typography
- Identify the closest matching Google Font to what's visible
- Import it at the top of the file
- Set the correct font-size, font-weight, line-height, and letter-spacing

### Icons
- Use Lucide via CDN: `<script src="https://unpkg.com/lucide@latest"></script>` then `lucide.createIcons()`
- Match the icon style visible in the design (outlined vs filled)
- Size them to match the reference

### Colors
- Define all colors as CSS variables
- Don't approximate — commit to the exact shades visible

### Responsiveness
- If the screenshot shows a desktop UI, implement desktop-first
- Add basic responsiveness unless the design is clearly a fixed-width component

### Interactive elements
- Make buttons, inputs, and links functional-feeling with hover/focus states
- Match the interaction style implied by the design (flat = subtle hover, elevated = dramatic hover)

## Step 4: Quality Check

Before delivering, mentally compare against the screenshot:
- [ ] Color palette matches
- [ ] Typography hierarchy matches (sizes, weights, spacing)
- [ ] Layout structure is accurate
- [ ] Component shapes, radii, and shadows match
- [ ] Spacing feels proportionally correct
- [ ] Icons are the right style and size
- [ ] Interactive states feel natural

## Handling Partial or Low-Quality Screenshots

- If the screenshot is low-res, infer best-guess values and note any assumptions
- If only a section is shown, implement that section faithfully and make reasonable assumptions about the rest
- If colors are ambiguous, pick the most likely values and list them as CSS variables so the user can easily adjust

## Output Format

Deliver the code as a file artifact. After the code:
- Briefly note any assumptions made (fonts guessed, icons approximated, etc.)
- List the CSS variables defined so the user knows what to tweak
- Ask if they want any adjustments

## Example Internal Monologue

> "I see a dark sidebar (~240px wide) with white icon+label nav items. The active item has a rounded-right pill highlight in a muted blue. The main area is a light gray (#F5F5F7-ish). Cards are white with subtle box shadows and 12px border radius. Heading is ~600 weight, probably a sans-serif like DM Sans or Plus Jakarta Sans..."