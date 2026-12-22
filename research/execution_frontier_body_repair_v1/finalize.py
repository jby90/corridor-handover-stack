"""Archive scoped evidence; do not promote a missing candidate to achievement."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mechanism_audit_v1.run import verified_history
from research.gradient_mpc_reference_v1.common import read,write,digest
from research.execution_frontier_body_repair_v1.markov_witness import witness
from research.temporal_enclosure_reference_v1.finalize import freeze


def check_history():
    verified_history()
    for key,expected in read(ROOT/'research/gradient_mechanism_audit_v1/stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected,key


def metadata():
    primary=HERE/'primary';ns={'a':'http://www.w3.org/2005/Atom'}
    entries=ET.parse(primary/'arxiv_metadata.xml').getroot().findall('a:entry',ns)
    papers=[]
    for entry in entries:
        url=entry.findtext('a:id',namespaces=ns)
        papers.append(dict(id=url.rsplit('/',1)[-1],title=' '.join(entry.findtext('a:title',namespaces=ns).split()),
            authors=[a.findtext('a:name',namespaces=ns) for a in entry.findall('a:author',ns)],
            date=entry.findtext('a:published',namespaces=ns),venue='arXiv preprint',url=url,
            provenance=['official arXiv Atom']))
    for filename in ('brunke_crossref.json','pin2011_crossref.json'):
        row=read(primary/filename)['message'];title=row['title'][0]
        matching=next((r for r in papers if r['title'].lower()==title.lower()),None)
        detail=dict(doi=row['DOI'],venue=row['container-title'][0],
            issue_date=row.get('published-print',{}).get('date-parts'),metadata_source='CrossRef REST')
        if matching:matching.update(detail);matching['provenance'].append('CrossRef REST')
        else:papers.append(dict(id=row['DOI'],title=title,**detail,
            authors=[' '.join((a.get('given',''),a.get('family',''))).strip() for a in row['author']],
            url='https://doi.org/'+row['DOI'],provenance=['CrossRef REST'],body_checked=False))
    assert len(papers)==5
    papers.extend([
        dict(id='pmlr-v267-jing25b',title='Safety Certificate against Latent Variables with Partially Unidentifiable Dynamics',
            authors=['Haoming Jing','Yorie Nakahira'],venue='ICML2025, PMLR267:28288-28303',year=2025,
            url='https://proceedings.mlr.press/v267/jing25b.html',provenance=['official PMLR metadata and PDF']),
        dict(id='pin2009acc',title='Networked Predictive Control of Constrained Nonlinear Systems: Recursive Feasibility and Input-to-State Stability Analysis',
            authors=['Gilberto Pin','Thomas Parisini'],venue='American Control Conference2009',year=2009,
            url='https://skoge.folk.ntnu.no/prost/proceedings/acc09/data/papers/1350.pdf',
            provenance=['official-hosted proceedings PDF via web'],body_not_same_as_TAC2011=True)])
    assert len({r['title'].lower() for r in papers})==7
    return papers


def main():
    assert not (HERE/'stage_audit.json').exists();check_history()
    retrieval=read(HERE/'retrieval.json');assert retrieval['complete'] and len(retrieval['records'])==10
    extract=read(HERE/'extraction.json');assert extract['complete'] and extract['records'][0]['pages']==16
    assert read(HERE/'supplement_retrieval.json')['success']
    suites=list(ET.parse(HERE/'validation.xml').getroot().iter('testsuite'))
    assert sum(int(r.attrib['tests']) for r in suites)==5
    assert not any(int(r.attrib.get(k,0)) for r in suites for k in ('errors','failures','skipped'))
    a,b,na,nb=witness()
    write(HERE/'markov_witness.json',dict(exact_rational=True,
        scope='noiseless no-contact zero-delay free-predictor submodel, not full native plant',
        first_gain=str(a['gain']),second_gain=str(b['gain']),
        commands=[str(r[2]) for r in a['rows']],same_current_physical_queue_cache=True,
        next_position=[str(na[0]),str(nb[0])],next_velocity=[str(na[1]),str(nb[1])],
        standard_gain_history_resolves_example=True,original_theory=False,
        does_not_disprove_existing_paper=True,does_not_disprove_full_controller_state_sufficiency=True))
    papers=metadata();write(HERE/'metadata.json',dict(unique_records=papers,count=7,
        same_Brunke_title_merged_by_verified_title=True,ACC2009_not_merged_with_TAC2011=True,
        v1_and_v2_body_versions_explicit=True))
    cached=[p for p in (HERE/'primary').iterdir() if p.is_file()]
    provenance={str(p.relative_to(ROOT)):digest(p) for p in cached}
    provenance.update({str(p.relative_to(ROOT)):digest(p) for p in (HERE/'page_checks').glob('*.png')})
    write(HERE/'primary_hashes.json',provenance)
    result=dict(complete=True,original_theory=False,goal_achieved=False,new_native_jobs=0,
        new_actor_training=False,independent_confirmation=False,positive_candidate_approved=False,
        scoped_body_checks=6,bibliographic_records=7,specialized_search_MCP_unavailable=True,
        official_metadata_APIs_succeeded=True,raw_initial_retrieval_statuses_retained=True,
        fetched_PDF_extraction_failure_recovered_without_environment_edit=True,
        TAC2011_body_not_read=True,NTNU_TLS_failure_not_bypassed=True,
        exact_rational_witness_verified=True,new_small_validation_tests=5,
        exact_reproduction_of_published_algorithm=False,exhaustive_novelty_check=False)
    write(HERE/'SUMMARY.json',result)
    lines=['# 机制与理论前提的本轮核查','',
        '前一目标轮次是进展，不是目标完成：标准细化参照已在原48场景完成48/48。本轮补做只读机制分解与正文级理论前提核查，没有新增任务仿真。','',
        '## 实验解释得到收紧','',
        'refine_J全部活动决策的预测代价下降总量中，候选择优占59.84%，后续梯度占40.16%；B阶段梯度占72.63%。比例不是任务成功率的因果贡献，不能替代闭环消融。',
        '完整记录见相邻gradient_mechanism_audit_v1/STAGE_REPORT_zh.md。','',
        '## 理论前提与重复风险','',
        '已对6篇选定正文的相关章节做前提核查，其中新增重点是ICML2025的部分不可辨识安全证书、PS2F2026的安全/稳定联合过滤，以及Hu2026的推断可靠性验证。细节、版本、公式/定理锚点和适用限制见BODY_LEDGER_zh.md。',
        '发现官方CBC元数据已到v2，补核对v2 Theorem2和Remark4，未把旧版本编号直接套用新版本。',
        '未知潜变量、记忆扩充、运行时推断、安全与稳定兼顾都不能单独作为本项目的理论原创点。尚未证明任何这些方法在其前提满足时失败，也未建立我们不被包含的新定理。','',
        '## 可运行的前提检查','',
        '3项有理数测试复核：两个未知恒定增益下，当前物理状态/有限队列/缓存相同，较早历史却改变下步预测。标准历史增广可消除歧义。该例只检查自由运动子模型的状态翻译，不是原任务新理论或完整当前控制器的不足证明。',
        '连同机制分解的2项测试，本轮5项小型验证全部通过；不把这5项包装成新的完整控制器效能回归。','',
        '## 仍未通过的目标门槛','',
        '原创候选：未通过。非包含性证明：未建立。独立完整任务超越强基线：未验证。研究目标保持active，不标完成。',
        '后续须给出相对于已知定理的明确差异、证明义务和相同因果信息下的决策实例；再开展机制消融与独立场景/多actor效能验证。不能只换名或增加模块。','',
        '所有获取失败、PDF提取恢复、书目元数据和原始正文哈希均保留。TAC2011只核对元数据，不冒充已读其正文；会议版本ACC2009另列。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    check_history()
    freeze(HERE,dict(original_theory=False,objective_achieved=False,new_native_jobs=0,new_small_validation_tests=5))
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==expected,key
    for key,expected in provenance.items():assert digest(ROOT/key)==expected,key
    status_path=ROOT/'research/intervention_opportunity_v1/continuation_status.json';status=read(status_path)
    status.update(goal_status='active',goal_achieved=False,previous_goal_turn_classification='progress',
        this_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='retrieval, extraction, five small tests and both audits terminal',
        required_sessions_running=False,terminal_exec_sessions={'2605':0,'24430':0})
    status['gradient_mechanism_audit_checkpoint']=dict(root=str(ROOT/'research/gradient_mechanism_audit_v1'),
        report='STAGE_REPORT_zh.md',state='complete_read_only_decomposition',original_theory=False,
        selection_share=.5983981665259362,gradient_share=.40160183347406375,causal_effect_identified=False)
    status['execution_frontier_body_repair_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        state='complete_scoped_primary_body_repair',summary=result,required_exec_sessions_running=False)
    status['next_actions']=[
        'LATEST: execution_frontier_body_repair_v1/BODY_LEDGER_zh.md; no positive original-theory candidate approved',
        'Jing2025 Assumption2.1 and Theorems3.2/3.4; PS2F2026 Theorems1/2; Brunke2022 Theorem1; Hu2026 distributional verification are actual closest premises to compare',
        'Do not call generic latent state/belief augmentation, probabilistic value filtering or safety-plus-stability new theory',
        'Mechanism decomposition is not a closed-loop ablation; still separate best-candidate selection, gradient and feedback warm-start with frozen full-task arms',
        'Qualify stronger refine_J reference on preregistered untouched scenes and more actors; preserve original mission and acceptance']+status.get('next_actions',[])
    write(status_path,status)
    print(result,flush=True)


if __name__=='__main__':main()
