import React, { useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight, ArrowUpRight, BookOpen, Bookmark, Check,
  ChevronLeft, ChevronRight, Compass, Database, FileText, Filter, GraduationCap,
  Layers, LogOut, Menu, Search, Sparkles, UserRound, X,
} from 'lucide-react'
import { api, query, modeLabel, sourceLabel, MODES, SESSION_KEY } from './api'
import './styles.css'

const PAGES = [
  ['recommendations', 'For you', Sparkles],
  ['discover', 'Discover papers', Compass],
  ['library', 'Saved papers', Bookmark],
  ['profile', 'Research profile', UserRound],
]
const PAGE_SIZE = 12
const readPage = () => PAGES.some(([id]) => id === location.hash.slice(1)) ? location.hash.slice(1) : 'recommendations'

function useResource(path, token, revision = 0) {
  const key = JSON.stringify([path, token, revision])
  const [state, setState] = useState({ key: '', data: null, error: null, loading: true })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    setState({ key, loading: true, data: null, error: null })
    api(path, { token, signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setState({ key, data, error: null, loading: false }) })
      .catch(error => { if (!controller.signal.aborted) setState({ key, data: null, error, loading: false }) })
    return () => controller.abort()
  }, [key, attempt])
  return { ...(state.key === key ? state : { loading: true, data: null, error: null }),
    retry: () => setAttempt(n => n + 1) }
}

function Brand() {
  return <div className="brand"><span className="brand-mark"><BookOpen size={22} strokeWidth={2.15}/></span><span>Research<span className="brand-accent">Hub</span></span></div>
}
function Notice({ children, kind = 'error', action }) {
  return <div className={'notice ' + kind} role={kind === 'error' ? 'alert' : 'status'}><div>{children}</div>{action}</div>
}
function Loading({ text = 'Loading…' }) {
  return <div className="loading" role="status"><span className="spinner" />{text}</div>
}
function Empty({ icon: Icon = BookOpen, title, text, action }) {
  return <div className="empty"><div className="empty-icon"><Icon size={26}/></div><h3>{title}</h3><p>{text}</p>{action}</div>
}
function ResultState({ result, text, children }) {
  if (result.loading) return <Loading text={text}/>
  if (result.error) return <Notice action={<button className="secondary small" onClick={result.retry}>Retry</button>}>{result.error.message}</Notice>
  return children(result.data)
}
function Auth({ onSuccess, message }) {
  const [register, setRegister] = useState(false)
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function submit(event) {
    event.preventDefault()
    setBusy(true); setError('')
    try {
      const response = await api('/api/auth/' + (register ? 'register' : 'login'),
        { method: 'POST', body: { email, password, ...(register ? {name} : {}) } })
      onSuccess(response.access_token)
    } catch (err) { setError(err.message) }
    finally { setBusy(false) }
  }
  return <main className="auth-shell">
    <section className="auth-story">
      <Brand/>
      <div className="story-content">
        <div className="story-rule"/>
        <h1>Discover research.<br/><em>Follow your curiosity.</em></h1>
        <p>A personal research workspace that learns from your interests and selected papers.</p>
        <div className="story-metrics"><div><strong>16,980</strong><span>Publications in CiteULike-a</span></div><div><strong>Top 10</strong><span>Personalized paper suggestions</span></div></div>
        <ul className="feature-list">
          <li><Search size={19}/> Discover papers by title, abstract and topic.</li>
          <li><Bookmark size={19}/> Build your own research library.</li>
          <li><Sparkles size={19}/> See the evidence behind recommendations.</li>
        </ul>
      </div>
      <div className="story-foot"><GraduationCap size={18}/> ResearchHub · Machine learning project</div>
    </section>
    <section className="auth-form-side">
      <div className="auth-card">
        <div className="mobile-brand"><Brand/></div>
        <div className="auth-icon"><BookOpen size={25}/></div>
        <h2>{register ? 'Create your account' : 'Welcome back'}</h2>
        <p className="muted">{register ? 'Start building your personalized research library.' : 'Sign in to your research workspace.'}</p>
        {message && <Notice kind="info">{message}</Notice>}
        {error && <Notice>{error}</Notice>}
        <form onSubmit={submit} className="auth-form">
          {register && <label>Full name<input value={name} onChange={e=>setName(e.target.value)} required maxLength={100} autoComplete="name" placeholder="Your name"/></label>}
          <label>Email address<input type="email" required maxLength={254} value={email} onChange={e=>setEmail(e.target.value)} autoComplete="email" placeholder="you@example.com"/></label>
          <label>Password<input type="password" required minLength={8} maxLength={128} value={password} onChange={e=>setPassword(e.target.value)} autoComplete={register ? 'new-password' : 'current-password'} placeholder="At least 8 characters"/></label>
          <button type="submit" className="primary auth-submit" disabled={busy}>{busy ? 'Please wait…' : register ? 'Create account' : 'Sign in'}<ArrowRight size={18}/></button>
        </form>
        <p className="auth-switch">{register ? 'Already have an account?' : 'New to ResearchHub?'} <button className="text-button" disabled={busy} onClick={()=>{setRegister(!register);setError('');setPassword('')}}>{register ? 'Sign in' : 'Create account'}</button></p>
      </div>
    </section>
  </main>
}

function PaperCard({ paper, onDetails, onBookmark, busy, recommended = false }) {
  return <article className={'paper-card ' + (recommended ? 'ranked' : '')}>
    {recommended && <div className="rank-number" aria-label={'Rank ' + paper.rank}>{String(paper.rank).padStart(2, '0')}</div>}
    <div className="paper-body">
      <div className="paper-title-row">
        <button className="paper-title" onClick={()=>onDetails(paper)}>{paper.title || 'Untitled publication'}</button>
        <button className={'bookmark-button ' + (paper.saved ? 'saved' : '')} aria-label={paper.saved ? 'Remove ' + paper.title : 'Save ' + paper.title}
          aria-pressed={paper.saved} disabled={busy} onClick={()=>onBookmark(paper)} title={paper.saved ? 'Remove from library' : 'Save to library'}><Bookmark size={20} fill={paper.saved ? 'currentColor' : 'none'}/></button>
      </div>
      <p className="abstract-preview">{paper.abstract || 'No abstract is available in the dataset.'}</p>
      {!!paper.tags?.length && <div className="tag-row">{paper.tags.slice(0, 4).map(tag=><span className="tag" key={tag.tag_id}>{tag.tag}</span>)}{paper.tags.length > 4 && <span className="more-tags">+{paper.tags.length-4}</span>}</div>}
      {recommended && <div className="why"><Sparkles size={17}/><div><strong>Why this paper?</strong><span className="evidence-source">{sourceLabel(paper.evidence?.source)}</span><p>{paper.explanation}</p></div></div>}
      <div className="paper-footer"><span className="paper-id">CiteULike ID {paper.citeulike_id}</span><button className="text-button details-link" onClick={()=>onDetails(paper)}>Read abstract <ArrowUpRight size={15}/></button></div>
    </div>
  </article>
}

function PaperDetail({ paper, token, onClose, onBookmark, busy, revision }) {
  const dialog = useRef(null)
  const resource = useResource('/api/papers/' + paper.paper_id, token, revision)
  useEffect(() => {
    const node = dialog.current
    node.showModal()
    return () => { if (node.open) node.close() }
  }, [])
  return <dialog className="detail-dialog" aria-label="Publication details" ref={dialog} onCancel={e=>{e.preventDefault();onClose()}} onClick={e=>{if(e.target===dialog.current)onClose()}}>
    <div className="dialog-inner">
      <div className="dialog-top"><div className="dialog-label"><FileText size={18}/> Publication details</div><button className="icon-button" aria-label="Close publication" onClick={onClose}><X size={21}/></button></div>
      <ResultState result={resource} text="Loading publication…">{full=><>
        <h2>{full.title || 'Untitled publication'}</h2>
        <div className="dialog-meta"><span>CiteULike ID {full.citeulike_id}</span><button className={full.saved ? 'secondary' : 'primary'} disabled={busy} onClick={()=>onBookmark(full)}><Bookmark size={17} fill={full.saved?'currentColor':'none'}/>{full.saved?'Remove saved paper':'Save paper'}</button></div>
        {paper.explanation && <div className="why"><Sparkles size={18}/><div><strong>Why this paper?</strong><span className="evidence-source">{sourceLabel(paper.evidence?.source)}</span><p>{paper.explanation}</p></div></div>}
        <h3>Abstract</h3><p className="full-abstract">{full.abstract || 'No abstract is available.'}</p>
        <h3>Research tags</h3><div className="tag-row">{full.tags?.length ? full.tags.map(t=><span key={t.tag_id} className="tag">{t.tag}</span>) : <p className="muted">No tags are available.</p>}</div>
      </>}</ResultState>
    </div>
  </dialog>
}

function ProfileSummary({ profile, ready, navigate }) {
  return <aside className="summary-panel">
    <div className="panel"><h3>Your research profile</h3>
      <div className="profile-mini"><span className="avatar large">{profile?.name?.trim()[0]?.toUpperCase() || 'R'}</span><div><strong>{profile?.name || 'Researcher'}</strong><span>{profile?.bookmark_count ?? '—'} saved {profile?.bookmark_count===1?'paper':'papers'}</span></div></div>
      <div className="summary-divider"/>
      <div className="mini-heading">Research interests</div>
      {profile?.interests ? <p className="interest-preview">{profile.interests}</p> : <p className="muted small-text">Add interests or save publications to personalize your suggestions.</p>}
      {!!profile?.keywords?.length && <div className="tag-row">{profile.keywords.slice(0,6).map(t=><span className="tag" key={t.term}>{t.term}</span>)}</div>}
      <button className="secondary wide" onClick={()=>navigate('profile')}>Edit research profile <ArrowRight size={16}/></button>
    </div>
    <div className="panel catalog-panel"><div className="catalog-heading"><span className="catalog-icon"><Database size={19}/></span><div><strong>{ready?.papers?.toLocaleString() || '—'}</strong><span>Catalog publications</span></div></div><p className="muted small-text">Browse the CiteULike-a research catalog and save papers to your library.</p><button className="text-button" onClick={()=>navigate('discover')}>Explore catalog <ArrowUpRight size={15}/></button></div>
  </aside>
}

function Recommendations({ token, revision, profile, ready, navigate, onDetails, onBookmark, saving }) {
  const [mode, setMode] = useState('auto')
  const result = useResource(query('/api/recommendations', { mode }), token, revision)
  const first = profile?.name?.trim().split(/\s+/)[0]
  return <>
    <div className="page-heading"><div><h1>{first ? 'For you, ' + first : 'For you'}</h1><p className="subtitle">Explore research that matches your interests and saved publications.</p></div></div>
    <div className="recommendation-layout">
      <section>
        {profile?.bookmark_count === 0 && !profile?.interests && <div className="onboarding"><span className="onboard-icon"><Layers size={24}/></span><div><h3>Make ResearchHub yours</h3><p>You are seeing popular papers. Add interests or save a few relevant publications to personalize your recommendations.</p><div className="onboarding-actions"><button className="primary small" onClick={()=>navigate('profile')}>Add interests <ArrowRight size={15}/></button><button className="text-button" onClick={()=>navigate('discover')}>Discover papers</button></div></div></div>}
        <div className="list-toolbar"><div><h2>Recommended papers</h2><p className="muted small-text">{result.data ? result.data.items.length + ' papers · ' + modeLabel(result.data.mode) : 'Personalized Top 10'}</p></div><label className="mode-picker"><span>Recommendation method</span><select value={mode} onChange={e=>setMode(e.target.value)} aria-label="Recommendation method">{MODES.map(([value,label])=><option key={value} value={value}>{label}</option>)}</select></label></div>
        <ResultState result={result} text="Generating recommendations…">{data=>data.items.length ?
          <div className="paper-list">{data.items.map(p=><PaperCard key={p.paper_id} paper={p} recommended onDetails={onDetails} onBookmark={onBookmark} busy={saving===p.paper_id}/>)}</div>
          : <Empty icon={Sparkles} title="No eligible suggestions" text="All available publications may already be saved. Remove a paper to see new suggestions."/>}</ResultState>
      </section>
      <ProfileSummary profile={profile} ready={ready} navigate={navigate}/>
    </div>
  </>
}
function Pagination({ total, offset, setOffset, limit = PAGE_SIZE }) {
  return <div className="pagination"><span>{total ? offset+1 : 0}–{Math.min(total, offset+limit)} of {total.toLocaleString()}</span><div><button className="secondary small" disabled={offset===0} onClick={()=>setOffset(Math.max(0, offset-limit))}><ChevronLeft size={16}/> Previous</button><button className="secondary small" disabled={offset+limit>=total} onClick={()=>setOffset(offset+limit)}>Next <ChevronRight size={16}/></button></div></div>
}
function TagFilter({ token, tag, onSelect }) {
  const [open, setOpen] = useState(false)
  const [value, setValue] = useState('')
  const result = useResource(open ? query('/api/tags',{q:value,limit:15}) : null, token)
  return <div className="tag-filter">
    <button type="button" className={'secondary filter-button '+(tag?'active-filter':'')} aria-expanded={open} onClick={()=>setOpen(!open)}><Filter size={17}/>{tag ? tag.tag : 'Filter by tag'}</button>
    {tag && <button type="button" className="icon-button" aria-label="Clear tag filter" onClick={()=>onSelect(null)}><X size={17}/></button>}
    {open && <div className="filter-popover"><label>Find a research tag<input value={value} onChange={e=>setValue(e.target.value)} placeholder="Search tags" maxLength={200}/></label><ResultState result={result} text="Finding tags…">{data=>data.items.length ? <div className="filter-options">{data.items.map(t=><button key={t.tag_id} type="button" onClick={()=>{onSelect(t);setOpen(false)}}>{t.tag}</button>)}</div> : <p className="muted">No matching tags.</p>}</ResultState><button type="button" className="text-button" onClick={()=>setOpen(false)}>Close</button></div>}
  </div>
}
function Discover({ token, revision, onDetails, onBookmark, saving, searchState, setSearchState }) {
  const [draftQ,setDraftQ] = useState(searchState.q)
  const [draftField,setDraftField] = useState(searchState.field)
  const { q, field, tag, offset } = searchState
  const result = useResource(query('/api/papers',{q,field,tag_id:tag?.tag_id,limit:PAGE_SIZE,offset}), token, revision)
  function submit(e) {e.preventDefault();setSearchState({q:draftQ.trim(),field:draftField,tag,offset:0})}
  return <>
    <div className="page-heading"><div><h1>Discover papers</h1><p className="subtitle">Search and explore the CiteULike-a publication catalog.</p></div></div>
    <div className="search-panel"><form className="search-form" onSubmit={submit}><div className="search-input"><Search size={21}/><input value={draftQ} onChange={e=>setDraftQ(e.target.value)} maxLength={200} aria-label="Search papers" placeholder="Search titles, abstracts, or research tags"/></div><select aria-label="Search field" value={draftField} onChange={e=>setDraftField(e.target.value)}><option value="all">All fields</option><option value="title">Title</option><option value="abstract">Abstract</option><option value="tag">Tag</option></select><button className="primary" type="submit">Search <ArrowRight size={17}/></button></form><div className="search-filters"><TagFilter token={token} tag={tag} onSelect={next=>setSearchState({...searchState,tag:next,offset:0})}/>{(q || tag) && <button className="text-button" onClick={()=>{setDraftQ('');setDraftField('all');setSearchState({q:'',field:'all',tag:null,offset:0})}}>Clear filters</button>}</div></div>
    <ResultState result={result} text="Searching the catalog…">{data=><><div className="list-toolbar"><div><h2>{q? 'Search results':'Browse publications'}</h2><p className="muted small-text">{data.total.toLocaleString()} {data.total===1?'paper':'papers'}{q ? ' matching “'+q+'”':''}</p></div></div>{data.items.length ? <><div className="paper-list">{data.items.map(p=><PaperCard key={p.paper_id} paper={p} onDetails={onDetails} onBookmark={onBookmark} busy={saving===p.paper_id}/>)}</div><Pagination total={data.total} offset={offset} setOffset={next=>setSearchState({...searchState,offset:next})}/></> : <Empty icon={Search} title="No matching publications" text="Try another search term or remove a filter."/>}</>}</ResultState>
  </>
}
function Library({ token, revision, onDetails, onBookmark, saving, navigate }) {
  const [offset,setOffset] = useState(0)
  const result = useResource(query('/api/bookmarks',{limit:PAGE_SIZE,offset}), token, revision)
  useEffect(()=>{if(result.data && offset >= result.data.total && offset>0)setOffset(Math.max(0,Math.floor((result.data.total-1)/PAGE_SIZE)*PAGE_SIZE))},[result.data,offset])
  return <><div className="page-heading"><div><h1>Saved papers</h1><p className="subtitle">Your personal research library. These selections help shape your recommendations.</p></div><button className="primary" onClick={()=>navigate('discover')}><Search size={17}/> Find papers</button></div><ResultState result={result} text="Loading your library…">{data=>data.items.length ? <><div className="list-toolbar"><h2>{data.total} saved {data.total===1?'paper':'papers'}</h2></div><div className="paper-list">{data.items.map(p=><PaperCard key={p.paper_id} paper={p} onDetails={onDetails} onBookmark={onBookmark} busy={saving===p.paper_id}/>)}</div><Pagination total={data.total} offset={offset} setOffset={setOffset}/></> : <Empty icon={Bookmark} title="Your library is empty" text="Save publications from Discover or your recommendations to build your research profile." action={<button className="primary" onClick={()=>navigate('discover')}>Discover papers <ArrowRight size={17}/></button>}/>}</ResultState></>
}
function ProfileForm({ profile, token, refresh, notify }) {
  const [name,setName]=useState(profile.name)
  const [interests,setInterests]=useState(profile.interests)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function submit(e) {
    e.preventDefault();setBusy(true);setError('')
    try { await api('/api/me',{token,method:'PUT',body:{name,interests}});notify('Research profile updated.');refresh() }
    catch(err){setError(err.message)} finally {setBusy(false)}
  }
  return <form className="panel profile-form" onSubmit={submit}><h2>Personal details</h2>{error&&<Notice>{error}</Notice>}<label>Full name<input required maxLength={100} value={name} onChange={e=>setName(e.target.value)}/></label><label>Email address<input readOnly value={profile.email}/></label><label>Research interests<textarea rows={5} maxLength={2000} value={interests} onChange={e=>setInterests(e.target.value)} placeholder="e.g. machine learning, information retrieval, human-computer interaction"/><span className="field-help">Enter topics or keywords that describe the research you want to discover.</span></label><div className="form-footer"><button className="primary" disabled={busy} type="submit">{busy?'Saving…':'Save changes'} <Check size={17}/></button></div></form>
}
function Profile({ profileResult, token, refresh, notify, navigate }) {
  return <><div className="page-heading"><div><h1>Research profile</h1><p className="subtitle">Manage your interests and understand the signals behind your recommendations.</p></div></div><ResultState result={profileResult} text="Loading your profile…">{p=><div className="profile-grid"><ProfileForm key={p.id} profile={p} token={token} refresh={refresh} notify={notify}/><section className="panel derived-profile"><h2>Learned interests</h2><p className="muted small-text">Computed from your saved publications and stated interests.</p><h3>Extracted keywords</h3>{p.keywords?.length ? <div className="tag-row">{p.keywords.map(t=><span className="tag" key={t.term}>{t.term}</span>)}</div> : <p className="muted small-text">Save papers or enter recognized keywords to build your profile.</p>}<h3>Semantic topic descriptors</h3>{p.topics?.length ? <div className="topic-list">{p.topics.map(t=><div key={t.axis} className="topic"><strong>Latent topic {t.axis+1}</strong><p>{t.terms.join(' · ')}</p></div>)}</div> : <p className="muted small-text">No semantic descriptors yet.</p>}<h3>Most frequent saved-paper tags</h3>{p.top_tags?.length ? <div className="tag-row">{p.top_tags.map(t=><span key={t.tag_id} className="tag">{t.tag} · {t.count}</span>)}</div> : <p className="muted small-text">No saved-paper tags yet.</p>}<button className="secondary wide" onClick={()=>navigate('recommendations')}>Explore recommendations <ArrowRight size={16}/></button></section></div>}</ResultState></>
}

function Workspace({ token, onSignOut, notify }) {
  const [page,setPage] = useState(readPage)
  const [revision,setRevision]=useState(0)
  const [detail,setDetail]=useState(null)
  const [saving,setSaving]=useState(null)
  const savingRef=useRef(false)
  const [menu,setMenu]=useState(false)
  const [searchState,setSearchState]=useState({q:'',field:'all',tag:null,offset:0})
  const profileResult=useResource('/api/me',token,revision)
  const status=useResource('/ready',null)
  const profile=profileResult.data
  const refresh=()=>setRevision(n=>n+1)
  useEffect(()=>{const handler=()=>{setPage(readPage());setMenu(false);window.scrollTo(0,0)}
    window.addEventListener('hashchange',handler);return()=>window.removeEventListener('hashchange',handler)},[])
  function navigate(next) { setPage(next); location.hash=next; setMenu(false);window.scrollTo(0,0) }
  async function bookmark(paper){
    if(savingRef.current)return
    savingRef.current=true;setSaving(paper.paper_id)
    try{await api('/api/bookmarks/'+paper.paper_id,{token,method:paper.saved?'DELETE':'PUT'});notify(paper.saved?'Paper removed from your library.':'Paper saved to your library.');refresh()}
    catch(error){notify(error.message,'error')}finally{savingRef.current=false;setSaving(null)}
  }
  async function logout(){
    try{await api('/api/auth/logout',{token,method:'POST'});onSignOut()}
    catch(error){onSignOut(error.status===401 ? '' : 'Signed out locally. The server session could not be revoked.')}
  }
  const common={token,revision,onDetails:setDetail,onBookmark:bookmark,saving,navigate}
  return <div className="app-shell">
    {menu&&<button className="mobile-overlay" aria-label="Close navigation" onClick={()=>setMenu(false)}/>}
    <aside className={'sidebar '+(menu?'open':'')}>
      <Brand/>
      <div className="sidebar-body">
        <nav aria-label="Main navigation">{PAGES.map(([id,label,Icon])=><button key={id} className={'nav-item '+(id===page?'active':'')} aria-current={id===page?'page':undefined} onClick={()=>navigate(id)}><Icon size={20}/><span>{label}</span>{id===page&&<span className="nav-dot"/>}</button>)}</nav>
      </div>
      <div className="sidebar-bottom">
        <div className="side-status"><span className={'status-dot '+(status.data?'online':status.loading?'pending':'offline')}/>{status.data?'Engine ready':status.loading?'Checking engine':'Engine unavailable'}</div>
        <div className="sidebar-profile"><span className="avatar">{profile?.name?.trim()[0]?.toUpperCase()||'R'}</span><div><strong>{profile?.name||'Researcher'}</strong><span>{profile?.email||'Your workspace'}</span></div></div>
        <button className="logout" onClick={logout}><LogOut size={18}/> Sign out</button>
      </div>
    </aside>
    <div className="workspace">
      <header className="topbar"><div className="topbar-left"><button className="icon-button mobile-menu" aria-label="Open navigation" onClick={()=>setMenu(true)}><Menu size={23}/></button><span className="breadcrumb">Research workspace</span><ChevronRight size={15} className="crumb-separator"/><span className="current-page">{PAGES.find(([id])=>id===page)[1]}</span></div><button className="header-action" aria-label="Search catalog" onClick={()=>navigate('discover')}><Search size={18}/><span>Search catalog</span></button></header>
      <main className="main-content">
        {status.error&&<Notice kind="info" action={<button className="secondary small" onClick={status.retry}>Check again</button>}>Recommendation engine unavailable. Start the API and generate the local catalog/model artifacts if needed.</Notice>}
        {page!=='profile' && profileResult.error && <Notice action={<button className="secondary small" onClick={profileResult.retry}>Retry profile</button>}>{profileResult.error.message}</Notice>}
        {page==='recommendations'&&<Recommendations {...common} profile={profile} ready={status.data}/>}
        {page==='discover'&&<Discover {...common} searchState={searchState} setSearchState={setSearchState}/>}
        {page==='library'&&<Library {...common}/>}
        {page==='profile'&&<Profile profileResult={profileResult} token={token} refresh={refresh} notify={notify} navigate={navigate}/>}
      </main>
    </div>
    {detail&&<PaperDetail key={detail.paper_id} paper={detail} token={token} onClose={()=>setDetail(null)} onBookmark={bookmark} busy={saving===detail.paper_id} revision={revision}/>}
  </div>
}
function App(){
  const [token,setToken]=useState(()=>sessionStorage.getItem(SESSION_KEY)||'')
  const [message,setMessage]=useState('')
  const [toast,setToast]=useState(null)
  const timeout=useRef(null)
  const notify=useCallback((text,kind='success')=>{clearTimeout(timeout.current);setToast({text,kind});timeout.current=setTimeout(()=>setToast(null),4500)},[])
  function signedOut(text=''){sessionStorage.removeItem(SESSION_KEY);setToken('');setMessage(text);setToast(null)}
  useEffect(()=>{const expired=()=>signedOut('Your session has expired. Sign in again.');window.addEventListener('researchhub:expired',expired);return()=>{window.removeEventListener('researchhub:expired',expired);clearTimeout(timeout.current)}},[])
  function signedIn(value){sessionStorage.setItem(SESSION_KEY,value);setMessage('');setToken(value);location.hash='recommendations'}
  return <>{token ? <Workspace key={token} token={token} onSignOut={signedOut} notify={notify}/> : <Auth onSuccess={signedIn} message={message}/>}
    {toast&&<div className={'toast '+toast.kind} role={toast.kind==='error'?'alert':'status'}>{toast.kind==='success'&&<Check size={19}/>}<span>{toast.text}</span><button className="icon-button" aria-label="Dismiss notification" onClick={()=>setToast(null)}><X size={17}/></button></div>}</>
}

createRoot(document.getElementById('root')).render(<App/>)
