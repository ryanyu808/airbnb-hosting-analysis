# Methods and results

## Source and sample

The team analyzed listings, calendar, and review exports identified as [Inside Airbnb’s Los Angeles-area data](https://insideairbnb.com/get-the-data/#los-angeles). The supplied listings record scrape dates from September 14–16, 2026. We audited file digests, identifiers, badge consistency, missingness, and join coverage. The archive’s [source audit](results/audit.json) describes the supplied inputs. It does not establish the original download path or any processing before the files reached the team.

| Cohort | Hosts | Use |
| --- | ---: | --- |
| All selected hosts | 20,912 | Full-sample badge comparisons |
| Recent review activity | 7,112 | Badge model with at least five recent reviews on the selected listing |
| Paired rating and badge cohort | 6,539 | Same activity screen, at least ten lifetime reviews, and an observed rating on the selected listing |

We sampled one listing per host with a fixed seed. Recent activity counts review events dated September 16, 2025 through September 16, 2026, inclusive. The rating outcome is a selected listing’s cumulative overall rating of at least 4.8 out of 5. The badge outcome is the observed host-level Superhost label. Review activity is a proxy for listing activity.

## Association models

We fit logistic regressions including all seven exploratory features plus property, neighborhood, and host controls. Models with review activity added review counts for the selected listing and the host’s portfolio. In the paired cohort, models also adjusted for the listing’s lifetime review volume.

For each feature, we averaged the modeled probability with that feature set to present and with it set to absent, keeping other inputs fixed. The difference is reported in percentage points. We used 500 host-level bootstrap refits with fixed feature encoding for the activity-adjusted active cohort and the paired models. The 95% percentile intervals are exploratory and unadjusted for multiple comparisons.

### All seven paired comparisons

Both outcomes use the same 6,539 hosts. Cells show adjusted percentage-point differences and 95% bootstrap intervals.

| Listing feature | Present | Recorded Superhost | Rating ≥4.8 |
| --- | ---: | ---: | ---: |
| Date-varying minimum stay | 2,359 | +2.18 [0.05, 4.42] | +2.76 [0.87, 4.85] |
| Coffee supplied | 4,149 | +2.33 [−0.17, 4.97] | +1.23 [−0.94, 3.27] |
| Smart lock | 1,567 | +2.20 [−0.29, 4.61] | +2.94 [0.89, 4.96] |
| Travel crib always on site | 358 | +1.38 [−3.56, 5.94] | +4.72 [0.81, 8.82] |
| Shades and extra bedding | 2,748 | +1.80 [−0.80, 4.02] | +1.11 [−1.05, 3.25] |
| Private entrance and self check-in | 3,427 | −1.73 [−3.70, 0.65] | −2.17 [−4.24, −0.16] |
| Coffee maker or espresso machine | 5,711 | +2.77 [−0.26, 6.46] | +3.42 [0.60, 6.74] |

See the [complete primary models](results/all_primary_models.csv) and the [review-threshold sensitivity checks](results/sensitivity.csv).

### Why review activity matters

For smart locks, the full-sample badge contrast was +7.80 points with property, location, and host controls and +2.17 points after adding review activity. The active-cohort estimate was +1.86 points with an interval of −0.59 to +4.48. The first two estimates use the same 20,912 hosts. The third estimate uses the 7,112-host activity cohort.

## Review phrase analysis

We analyzed 186,318 nonempty comments within the recent window and averaged the share of matched comments within each host first, giving each included host equal weight. Quiet-related wording appeared in 17.12% of comments for Superhosts and 13.46% for other hosts on this host-weighted basis. The dictionary matches phrasing, including some complaints and negations. See the [theme totals](results/review_themes.csv) and [phrase dictionary](results/review_dictionary.csv).

## Proposed coffee-equipment pilot

Recruit existing hosts with recent activity and one eligible listing without a coffee maker. Randomize at the host level to an immediate equipment offer or an offer after a shared 12-week follow-up. Track whether the equipment stays working and stocked. Send the same coffee-experience question after each completed stay in both groups. Record response coverage and recurring cost per completed stay. This is a feasibility design. Any eventual estimate of impact would come from intervention data.

## Interpretation

Amenities, activity, and outcomes were measured from a retrospective snapshot. Changes in amenities can precede or follow reviews, and unmeasured differences may influence the comparisons. The paired cohort represents listings with review history. The seven features and highlighted results were exploratory. Use the estimates to prioritize questions a host can investigate and test.
