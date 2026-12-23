# Study 2 broken-button family review

**17 December 2026 · Cohort assessment**

**Family 29 is the only one of the 40 with provisional image roles.** Earlier human reviews agreed with the archive for both views without opening suggestions. The submitted boxes met the overlap rule. Both images show visible loss of button material. Family 5 also had human label agreement. The extended scene comparison identified likely garment relatives in other groups and moved family 5 onto the scene hold.

|Disposition|Families|Reason|
|---|---:|---|
|Provisional role shortlist|1|Family 29 has agreement in both views and no additional group flagged by the extended scene screen.|
|Scene check required|12|Includes the new family 5 warning. Recurring plaid, patterned trim or a ring-shaped button links candidate and other views. Family 8 also has a box disagreement in a related view.|
|Broken-button label check required|2|Family 16 has an ambiguous white button notch. A related image in family 45 has an earlier no-visible-defect call.|
|Earlier exclusions or holds|25|Preserve the protected, disputed or previously flagged groups.|

The [case decisions](family_dispositions.csv) record each family and its specific reason. I examined [57 views](comparison_sources.csv), including two designated images for each of the 15 families outside the prior-hold queue and available similar views. The comparison sheets show [the first set](neighbors_1.jpg) and [the second set](neighbors_2.jpg). The existing nine-pair crops provide additional detail. The previous wider review also contains 61 alternative families outside the 40. All 61 have historical holds. There is no unreviewed reserve of passing pairs in those records.

I compared the four views from families 5 and 29 against 2,065 available Islam images using local features, giving 8,256 directional comparisons. The screen omitted guarded images and used six geometric inliers as a review trigger. The family 5 comparisons found four files in three other groups. The strongest, IMG_8404, matched one view with 18 inliers and the other with 12. Inspection found corresponding placket stitching, woven shapes and folds in IMG_8404, IMG_8020 and IMG_8021. Their buttons differ in appearance. The evidence supports a garment-level hold. Family 29 showed strong in-family matches and had no out-of-family match at the review threshold. A feature screen can miss matches. [Family 5 evidence](family5_scene_links.csv) · [All feature comparisons](reviewed_family_geometry.csv)

## Draft roles and exclusions

The [role draft](draft_roles.csv) selects the lower SHA-256 view as the scoring image and the other as the training relative. This is a reproducible draft choice made without model scores. Exposure arm assignment awaits a qualified cohort. Both files share a base archive filename, so the design measures the effect of exposure to an archive variant of the same scene.

The [Study 2 exclusion review](study2_exclusion_review.csv) identifies six files in the current 1,051-slot proposal that belong to provisional challenge families and one more, T023, in a group linked to family 5. Keep all seven out of any shared split while these cases are under Study 2 review. After assignment, each arm receives only its designated relatives. These exclusions document overlap for Study 2 preparation.

## Research decision

The cohort has only one provisional family, so a balanced two-arm crossover is currently infeasible. The original protocol treats a shortfall from 40 as exploratory. With the current evidence, further independent broken-button families would be needed before making the crossover the primary study. Study 3 still has its separate clean-cohort and calibration requirements. The training schedule remains blocked.

The reproducible review uses `compare_families.py`, `scene_geometry.py` and `dispositions.py` in this folder, in that order, with the earlier readiness evidence available.
