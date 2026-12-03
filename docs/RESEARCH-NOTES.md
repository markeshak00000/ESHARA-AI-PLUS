# Research notes and references

These notes are original summaries to help explain the project. They are not reproductions of textbook chapters.

## A. Signed languages are natural languages, not a universal gesture code

There is no single sign language shared by all Deaf communities. Signed languages differ in their lexicons, grammar, and histories. A system that supports multiple signed languages must maintain separate language packs and validate each pack with its community; changing the interface language is not translation.

Reference: open-access scientific review, “Gesture links language and cognition for spoken and signed languages,” including a section on facts about sign languages: https://pmc.ncbi.nlm.nih.gov/articles/PMC12352414/

## B. Hand landmarks are input features, not translations

MediaPipe Hand Landmarker returns up to 21 hand landmarks, with image/world coordinates and handedness information. The task localizes hands; a separate recognition model must learn which patterns correspond to a selected label.

Reference: Google AI Edge documentation: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker

## C. Egyptian Sign Language research dataset

The Version 3 page for “Egyptian Sign Language” describes recordings of 55 commonly used Egyptian Sign Language words, with 3–10 video samples per class and 400+ videos. It is published on Mendeley Data and lists CC BY 4.0. Always review the dataset page and the license terms before downloading, modifying, or redistributing its videos. The dataset itself is not bundled in this repository.

Reference: Ahmed Métwalli (2026), “Egyptian Sign Language,” Mendeley Data, Version 3, DOI 10.17632/39tbt2jd7r.3: https://data.mendeley.com/datasets/39tbt2jd7r

## D. Further reading

1. Joseph C. Hill, Diane C. Lillo-Martin & Sandra K. Wood, *Sign Languages: Structures and Contexts*, 2nd edition, Routledge, 2025. The publisher describes coverage of phonology, morphology, syntax, acquisition, variation, language attitudes and policy. https://www.routledge.com/Sign-Languages-Structures-and-Contexts/Hill-Lillo-Martin-Wood/p/book/9781003450405
2. Erin Wilkinson & Jill P. Morford, *Understanding Signed Languages*, Routledge, 2024. The publisher describes an introduction to signed-language science drawing on studies from languages around the world. https://www.routledge.com/Understanding-Signed-Languages/Wilkinson-Morford/p/book/9781003248460
3. Adam Schembri, Jordan Fenlon, Kearsy Cormier & Trevor Johnston, *Sign Language Linguistics: Exploring BSL and ASL*, Cambridge University Press, 2026. The publisher describes a comparative textbook covering structure and use of BSL and ASL. https://www.cambridge.org/highereducation/books/sign-language-linguistics/5E3963B66640E842526593FB85E1F04E

## E. Implementation and deployment references

- MediaPipe Tasks Vision package: https://www.npmjs.com/package/@mediapipe/tasks-vision
- MediaPipe Web setup: https://developers.google.com/edge/mediapipe/solutions/setup_web
- GitHub Pages custom workflows: https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages

4. Abdennour Boulesnane, Lyna Bellil & Maissoun Ghouzlen Ghiri (2026), “ASLAD-190K: Arabic Sign Language Alphabet Dataset consisting of 190,000 Images,” Mendeley Data, Version 3, DOI 10.17632/2fgpn5dwgc.3. The dataset page describes 190,000 RGB images across 32 Arabic sign-language alphabet classes and lists CC BY 4.0. It is an image/alphabet resource, not a full Egyptian Sign Language video corpus, and is not bundled here. https://data.mendeley.com/datasets/2fgpn5dwgc/3
5. Roland Pfau, Markus Steinbach & Bencie Woll (eds.), *Sign Language: An International Handbook*, De Gruyter Mouton, 2012. A multi-author reference covering linguistic typology, grammar, psycholinguistics, neurolinguistics, sociolinguistics and language documentation. https://www.degruyterbrill.com/document/doi/10.1515/9783110261325/html
6. Rachel Sutton-Spence & Bencie Woll, *The Linguistics of British Sign Language: An Introduction*, Cambridge University Press, 1999. An introduction to BSL structure and use, including sentence construction, questions, negation, non-manual features and morphology. https://www.cambridge.org/highereducation/books/the-linguistics-of-british-sign-language/D661D069EC7649C50465FBEDB683DF26
