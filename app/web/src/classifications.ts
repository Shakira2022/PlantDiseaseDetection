export type Classification = {
  crop: string
  name: string
  kind: 'Healthy' | 'Fungal disease' | 'Bacterial disease' | 'Viral disease' | 'Pest damage' | 'Disease complex'
  description: string
}

const healthy = (crop: string): Classification => ({
  crop, name: 'Healthy', kind: 'Healthy',
  description: `The dataset label for a ${crop.toLowerCase()} leaf without the named disease conditions represented in this collection.`,
})

export const classifications: Classification[] = [
  { crop: 'Apple', name: 'Apple scab', kind: 'Fungal disease', description: 'A fungal leaf and fruit disease commonly associated with dark, scabby lesions.' },
  { crop: 'Apple', name: 'Black rot', kind: 'Fungal disease', description: 'A fungal disease that can cause dark leaf spots, fruit rot, and cankers.' },
  { crop: 'Apple', name: 'Cedar apple rust', kind: 'Fungal disease', description: 'A rust disease that alternates between apple and juniper hosts and can produce orange leaf spots.' },
  healthy('Apple'), healthy('Blueberry'),
  { crop: 'Cherry (including sour)', name: 'Powdery mildew', kind: 'Fungal disease', description: 'A fungal condition often visible as a powdery white growth on leaf surfaces.' },
  healthy('Cherry (including sour)'),
  { crop: 'Corn (maize)', name: 'Cercospora leaf spot (gray leaf spot)', kind: 'Fungal disease', description: 'A fungal leaf-spot condition associated with narrow gray or tan lesions.' },
  { crop: 'Corn (maize)', name: 'Common rust', kind: 'Fungal disease', description: 'A rust disease that can form raised reddish-brown pustules on leaves.' },
  { crop: 'Corn (maize)', name: 'Northern leaf blight', kind: 'Fungal disease', description: 'A fungal disease associated with long, elliptical gray-green to tan leaf lesions.' },
  healthy('Corn (maize)'),
  { crop: 'Grape', name: 'Black rot', kind: 'Fungal disease', description: 'A fungal disease that can affect grape leaves and fruit, producing dark spots and rot.' },
  { crop: 'Grape', name: 'Esca (black measles)', kind: 'Disease complex', description: 'A grapevine trunk-disease complex that can be associated with distinctive leaf discoloration.' },
  { crop: 'Grape', name: 'Leaf blight (Isariopsis leaf spot)', kind: 'Fungal disease', description: 'A fungal leaf-spot category associated with dark, expanding leaf lesions.' },
  healthy('Grape'),
  { crop: 'Orange', name: 'Huanglongbing (citrus greening)', kind: 'Bacterial disease', description: 'A serious citrus disease associated with uneven leaf yellowing and fruit quality decline.' },
  { crop: 'Peach', name: 'Bacterial spot', kind: 'Bacterial disease', description: 'A bacterial disease that can produce small dark spots on peach leaves and fruit.' },
  healthy('Peach'),
  { crop: 'Bell pepper', name: 'Bacterial spot', kind: 'Bacterial disease', description: 'A bacterial disease associated with small water-soaked or dark leaf lesions.' },
  healthy('Bell pepper'),
  { crop: 'Potato', name: 'Early blight', kind: 'Fungal disease', description: 'A leaf-spot disease often associated with dark lesions that can show concentric rings.' },
  { crop: 'Potato', name: 'Late blight', kind: 'Disease complex', description: 'A destructive blight caused by an oomycete, often associated with rapidly expanding dark lesions.' },
  healthy('Potato'), healthy('Raspberry'), healthy('Soybean'),
  { crop: 'Squash', name: 'Powdery mildew', kind: 'Fungal disease', description: 'A fungal condition commonly visible as white powdery patches on leaves.' },
  { crop: 'Strawberry', name: 'Leaf scorch', kind: 'Fungal disease', description: 'A leaf disease associated with small dark spots that may merge and give leaves a scorched appearance.' },
  healthy('Strawberry'),
  { crop: 'Tomato', name: 'Bacterial spot', kind: 'Bacterial disease', description: 'A bacterial leaf-spot condition that can form dark or water-soaked lesions.' },
  { crop: 'Tomato', name: 'Early blight', kind: 'Fungal disease', description: 'A leaf-spot disease often associated with dark lesions and concentric ring patterns.' },
  { crop: 'Tomato', name: 'Late blight', kind: 'Disease complex', description: 'An oomycete blight that can cause fast-spreading dark lesions on leaves and stems.' },
  { crop: 'Tomato', name: 'Leaf mold', kind: 'Fungal disease', description: 'A fungal disease that can cause pale patches above and olive-green mold below leaves.' },
  { crop: 'Tomato', name: 'Septoria leaf spot', kind: 'Fungal disease', description: 'A fungal leaf disease associated with many small circular spots and dark margins.' },
  { crop: 'Tomato', name: 'Spider mites (two-spotted spider mite)', kind: 'Pest damage', description: 'Damage caused by sap-feeding mites, often seen as stippling, yellowing, or webbing.' },
  { crop: 'Tomato', name: 'Target spot', kind: 'Fungal disease', description: 'A fungal leaf-spot disease associated with brown lesions that may show target-like rings.' },
  { crop: 'Tomato', name: 'Tomato yellow leaf curl virus', kind: 'Viral disease', description: 'A viral disease associated with leaf curling, yellowing, and reduced plant growth.' },
  { crop: 'Tomato', name: 'Tomato mosaic virus', kind: 'Viral disease', description: 'A viral disease associated with mottled light and dark leaf patterns and leaf distortion.' },
  healthy('Tomato'),
]
