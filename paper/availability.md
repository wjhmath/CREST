# Data and code availability drafts

## Data Availability

The panel-level source data are supplied in `CREST_Source_Data.xlsx`. The
[figure-to-source-data index](source-data.md) identifies the relevant worksheet
for each main and supplementary figure. The Figure 7b cell and nuclear outlines
accompany the manuscript source-data material as the two `ROI_vertices` files.

The simulation uses the [10x Genomics Fresh 68k PBMCs Donor A dataset](https://www.10xgenomics.com/datasets/fresh-68-k-pbm-cs-donor-a-1-standard-1-1-0).
The real-data benchmark lineage identifies these GEO series
[GSE103322](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103322),
[GSE103354](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103354),
[GSE115469](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115469),
[GSE119531](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119531),
[GSE139658](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139658),
[GSE150580](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150580),
[GSE159115](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159115),
[GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378),
[GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122),
[GSE223155](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE223155),
[GSE45719](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE45719),
[GSE63473](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63473),
[GSE67835](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE67835),
[GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133),
and [GSE93374](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93374).
In the analysis records, GSE194122 contributes two benchmark entries and
GSE159115 and GSE63473 are indexed by their normal and retina subsets,
respectively. Crohn, PBMC3k, Pollen, and Tonsil use the named benchmark entries
in the lineage records.

The human pancreas example uses [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133).
The kidney analysis uses [GSE139107](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139107)
for discovery, [GSE207020](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207020)
for external RNA, and the [Xuanyuan et al. Xenium dataset, GSE269719](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE269719)
for spatial projection. Aortic single-cell proteomics source files are indexed
by [MassIVE MSV000097486](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000097486)
and described in the [Saddic et al. source study](https://pubmed.ncbi.nlm.nih.gov/41785993/).
The spatial brain analysis uses [10x Genomics Xenium Prime 5K fresh-frozen
mouse brain hemisphere](https://www.10xgenomics.com/datasets/xenium-prime-fresh-frozen-mouse-brain)
and a frozen Allen computational reference. The melanoma clone-recovery
example uses [GSE279162](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279162).

For figure reproduction, obtain
`CREST_experimental_reproduction_20261208.tar.gz` and its companion checksum
from the [existing repository release](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08)
using the project access supplied for review. The archive contains the November
28 manuscript Source Data workbook, frozen predictions, saved analysis inputs,
reference PDFs, and the original code snapshot. The archive SHA-256 is
`bc8df4e6ff77985da6fff29e594233bdea95373ce7d07c6c3d17d6eafef1c0f3`.
See the [Linux replay instructions](README.md#restore-the-frozen-bundle-on-linux).

## Code Availability

The [CREST repository](https://github.com/wjhmath/CREST) is the project
repository. The delivery checkout organizes the method source in `src/crest/`,
the figure workflow in `paper/`, and the spatial example in `tutorial/`. The
[existing frozen release](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08)
provides the archived code snapshot and pinned inputs. The organized code uses
the same frozen inputs. The delivery acceptance receipt pairs the exact checkout commit with the frozen archive SHA-256. The [environment manifest](manifests/environment.json)
gives the versions verified for figure replay, including Python 3.9.23,
Matplotlib 3.9.4, NumPy 1.24.4, pandas 2.3.1, SciPy 1.13.1, openpyxl 3.1.5,
and PyMuPDF 1.24.14. The [renderer guide](README.md) and the separate
[tutorial instructions](../tutorial/spatial.md) describe the two entry points. The [recorded method settings](method-settings.md)
summarize preprocessing, original fit arguments, and the roles of the datasets.

## Author handoff

- Supply the intended submission or reviewer link, final code commit or tag,
  and the code license statement approved for the delivery checkout.
- Confirm the distribution route and terms for the frozen data package and
  third-party inputs. Add the archive DOI to the manuscript if one is assigned.
- Complete the original-study citations for the named benchmark datasets and
  the exact Allen reference release. Include the two manuscript-side Figure 7b
  ROI vertex files with the submitted source data materials.
