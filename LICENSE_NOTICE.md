# License & compliance notice

Read this before you sell or distribute PeopleCount. Two separate things matter:
the license of the detection engine, and the privacy posture of the product.

## 1. Detection engine license (act on this first)

PeopleCount uses **Ultralytics YOLO**, which is licensed under **AGPL-3.0**.
AGPL is a strong copyleft license: if you offer a closed-source commercial
product or SaaS built on it, you are generally required to release your own
source code under AGPL as well.

You have three compliant paths:

1. **Buy an Ultralytics Enterprise license** — removes the AGPL obligation and
   is the normal route for a commercial product. Contact Ultralytics for pricing.
2. **Open-source your application under AGPL-3.0** — viable if your business
   model is services/support rather than closed software.
3. **Swap the detector for a permissively licensed model** — e.g. a
   MIT/Apache-2.0 person detector. `peoplecount/detector.py` is deliberately the
   only file that touches Ultralytics, so this is a contained change.

Do not ship to a paying customer until one of these is resolved.

## 2. Privacy posture (your main selling point)

PeopleCount is built to stay outside biometric regulation by **never
identifying anyone**:

- It uses only the COCO "person" class. It extracts **no facial geometry**,
  builds **no biometric templates**, and performs **no matching** against any
  gallery of known people.
- Tracking IDs are ephemeral session integers. They mean nothing outside a
  single run and are never persisted.
- `--no-image-retention` processes each frame and discards it; only aggregate
  numbers (CSV/JSON) are written to disk.
- `--blur-faces` blurs head regions on anything displayed or saved.

Why this matters, by region (verify with counsel for your jurisdiction):

- **EU (GDPR / AI Act):** biometric rules key off *unique identification*.
  Anonymous counting is minimal-risk. Strengthen the claim with edge processing
  and no image retention. France (CNIL) still treats incidental capture of
  identifiable RGB images as processing — ship signage and a DPIA template.
- **US (BIPA/CUBI/WA):** these laws target biometric *identifiers*. Head/body
  detection with no facial-geometry extraction stays clear of them.
- **Russia (152-FZ):** per Roskomnadzor guidance, video not used to establish
  identity is not biometric processing. Since 2025, breach fines are turnover-
  based, so a "we store no personal data" architecture is a real selling point.

**These are engineering and marketing guidelines, not legal advice.** Anonymous
counting is not prohibited anywhere surveyed, but obligations still vary by
country and deployment. Have a lawyer review your specific use before you sell.
